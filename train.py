import pandas as pd
import torch
from unsloth import FastLanguageModel
from src.mcts_tot import TreeOfThoughtMCTS
import os
import re

def main():
    checkpoint_path = os.path.abspath("checkpoints/checkpoint-12500")
    
    print(f"Loading model from {checkpoint_path}...")
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=checkpoint_path,
        max_seq_length=2048,
        dtype=None,
        load_in_4bit=True,
    )

    FastLanguageModel.for_inference(model)
    print("✅ Loaded from checkpoint with Unsloth!")

    mcts = TreeOfThoughtMCTS(
        model=model,
        tokenizer=tokenizer,
        n_simulations=50,         
        max_depth=12,
        c_puct=1.5,                
        n_branches=3,
        temperature=0.7,
        gamma=0.95,                 
        process_reward_type="self_critic",
        process_reward_scale=0.5,  
        terminal_reward_correct=10.0,
        terminal_reward_incorrect=-5.0,
        terminal_reward_complete=-5.0,
        buffer_capacity=10000,
    )

    optimizer = torch.optim.Adam(mcts.policy_net.parameters(), lr=1e-4, weight_decay=1e-4)

    print("\n=== Training on GSM8K Subset ===")

    train_parquet_path = os.path.abspath("data/gsm8k-subset/train.parquet")
    if not os.path.exists(train_parquet_path):
        print(f"Error: Training data not found at {train_parquet_path}")
        return

    train_subset = pd.read_parquet(train_parquet_path)
    n_train = len(train_subset)

    log_file = 'mcts_training_log_exp002_selfcritic.jsonl'
    print(f"Logging detailed stats to {log_file}")

    for idx, row in train_subset.iterrows():
        problem = row['question']
        answer = row['answer']

        ground_truth = mcts._extract_answer(answer)

        best_steps, score = mcts.search(
            problem,
            ground_truth_answer=ground_truth,
            problem_idx=idx
        )

        predicted = mcts.stats['predicted_answer'][-1]

        if predicted is None and best_steps:
            print("WARNING: No prediction extracted!")
            
        is_correct = mcts.stats['is_correct'][-1]
        reached_terminal = mcts.stats['reached_terminal'][-1]
        terminal_reward = mcts.stats['terminal_reward'][-1]
        step_rewards = mcts.stats['step_rewards'][-1]

        mcts.log_last_problem_to_jsonl(log_file)

        print(f"\n[{idx+1}/{n_train}] Problem: {problem}...")
        print(f"GT: {ground_truth} | Pred: {predicted} | Correct: {is_correct} | "
              f"Terminal: {reached_terminal} | Total rewards in reasoning path: {score:.2f} | Steps: {len(best_steps)}")
        print(f"Rewards: {step_rewards} + Terminal: {terminal_reward}")

        print(f"\nReasoning chain ({len(best_steps)} steps):")
        for i, (step, is_final) in enumerate(best_steps, 1):
            print(f"  {i}. {step} {'[FINAL]' if is_final else ''}")

        if predicted is None or not reached_terminal:
            print("\n" + "="*80)
            if predicted is None:
                print("WARNING: Still no prediction.")
            if not reached_terminal:
                print("WARNING: Did not reach terminal state (no #### found)!")

            print(f"Saving error checkpoint for problem {idx+1}...")
            mcts.save_policy_model(f'policy_network_checkpoint_exp001_selfcritic_{idx+1}_error.pt', optimizer)
            print("="*80 + "\n")

        print(f"\nTraining policy network after {idx+1} problems...")
        mcts.train_policy_net(optimizer, batch_size=32, epochs=3)

        if mcts.stats['cumulative_accuracy']:
             print(f"Cumulative Accuracy: {mcts.stats['cumulative_accuracy'][-1]:.4f}")

        mcts.save_policy_model(f'policy_network_checkpoint_exp001_selfcritic_{idx+1}.pt', optimizer)
        mcts.save_statistics('mcts_training_stats_checkpoint_exp001_selfcritic')

    mcts.print_summary()
    mcts.save_statistics('mcts_training_stats_exp002_selfcritic')
    mcts.save_policy_model('policy_network_final_exp002_selfcritic.pt', optimizer)

if __name__ == "__main__":
    main()
