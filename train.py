import pandas as pd
import torch
from unsloth import FastLanguageModel
from src.mcts_tot import TreeOfThoughtMCTS
import os
import argparse

def parse_args():
    parser = argparse.ArgumentParser(description="Train MCTS Policy Network")
    
    # Model & Data paths
    parser.add_argument("--checkpoint_path", type=str, default="checkpoints/checkpoint-12500", help="Path to the model checkpoint")
    parser.add_argument("--train_data", type=str, default="data/gsm8k-subset/train.parquet", help="Path to training data parquet")
    parser.add_argument("--log_file", type=str, default="mcts_training_log.jsonl", help="Path to log file")
    
    # MCTS Hyperparameters
    parser.add_argument("--n_simulations", type=int, default=50, help="Number of MCTS simulations per step")
    parser.add_argument("--max_depth", type=int, default=12, help="Maximum depth of reasoning tree")
    parser.add_argument("--n_branches", type=int, default=3, help="Number of branches to explore per node")
    parser.add_argument("--c_puct", type=float, default=1.5, help="Exploration constant")
    parser.add_argument("--temperature", type=float, default=0.7, help="Sampling temperature")
    
    # Training Hyperparameters
    parser.add_argument("--lr", type=float, default=1e-4, help="Learning rate")
    parser.add_argument("--epochs", type=int, default=3, help="Epochs per training step")
    parser.add_argument("--batch_size", type=int, default=32, help="Batch size for policy training")
    
    return parser.parse_args()

def main():
    args = parse_args()
    
    checkpoint_path = os.path.abspath(args.checkpoint_path)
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
        n_simulations=args.n_simulations,         
        max_depth=args.max_depth,
        c_puct=args.c_puct,                
        n_branches=args.n_branches,
        temperature=args.temperature,
        gamma=0.95,                 
        process_reward_type="self_critic",
        process_reward_scale=0.5,  
        terminal_reward_correct=10.0,
        terminal_reward_incorrect=-5.0,
        terminal_reward_complete=-5.0,
        buffer_capacity=10000,
    )

    optimizer = torch.optim.Adam(mcts.policy_net.parameters(), lr=args.lr, weight_decay=1e-4)

    print("\n=== Training on GSM8K Subset ===")
    
    if not os.path.exists(args.train_data):
        print(f"Error: Training data not found at {args.train_data}")
        return

    train_subset = pd.read_parquet(args.train_data)
    n_train = len(train_subset)

    print(f"Logging detailed stats to {args.log_file}")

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

        mcts.log_last_problem_to_jsonl(args.log_file)

        print(f"\n[{idx+1}/{n_train}] Problem: {problem[:50]}...")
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
            mcts.save_policy_model(f'policy_network_checkpoint_{idx+1}_error.pt', optimizer)
            print("="*80 + "\n")

        print(f"\nTraining policy network after {idx+1} problems...")
        mcts.train_policy_net(optimizer, batch_size=args.batch_size, epochs=args.epochs)

        if mcts.stats['cumulative_accuracy']:
             print(f"Cumulative Accuracy: {mcts.stats['cumulative_accuracy'][-1]:.4f}")

        mcts.save_policy_model(f'policy_network_checkpoint_{idx+1}.pt', optimizer)
        mcts.save_statistics('mcts_training_stats_checkpoint')

    mcts.print_summary()
    mcts.save_statistics('mcts_training_stats_final')
    mcts.save_policy_model('policy_network_final.pt', optimizer)

if __name__ == "__main__":
    main()
