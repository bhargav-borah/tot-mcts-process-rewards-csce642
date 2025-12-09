import pandas as pd
import torch
from unsloth import FastLanguageModel
from src.mcts_tot import TreeOfThoughtMCTS
import os
import json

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
        gamma=1.0,                 
        process_reward_type="self_critic", 
        process_reward_scale=0.5,  
        terminal_reward_correct=10.0,
        terminal_reward_incorrect=-5.0,
        terminal_reward_complete=-5.0,
        buffer_capacity=10000,
    )

    policy_path = 'policy_network_final.pt'
    
    if os.path.exists(policy_path):
        print(f"Loading trained policy network from {policy_path}...")
        checkpoint = torch.load(policy_path, map_location=mcts.device)

        if isinstance(checkpoint, dict) and 'model_state_dict' in checkpoint:
            print("Loading model state from checkpoint dictionary...")
            mcts.policy_net.load_state_dict(checkpoint['model_state_dict'])
        else:
            mcts.policy_net.load_state_dict(checkpoint)

        mcts.policy_net.eval() 
    else:
        print(f"WARNING: {policy_path} not found. Running with initialized weights (random).")

    test_parquet_path = os.path.abspath("data/gsm8k-subset/test.parquet")
    if not os.path.exists(test_parquet_path):
        print(f"Error: Test data not found at {test_parquet_path}")
        return

    test_subset = pd.read_parquet(test_parquet_path)
    print(f"Loaded {len(test_subset)} test examples.")

    n_test = len(test_subset) 
    results = []

    print(f"\n=== Running Inference on {n_test} Examples ===")

    for idx, row in test_subset.iterrows():
        problem = row['question']
        answer = row['answer']
        ground_truth = mcts._extract_answer(answer)

        print(f"\nTest Problem {idx+1}/{n_test}: {problem[:50]}...")

        best_steps, score = mcts.search(
            problem,
            ground_truth_answer=ground_truth,
            collect_training_data=False,
            problem_idx=idx
        )

        predicted = mcts.stats['predicted_answer'][-1]
        is_correct = mcts.stats['is_correct'][-1]

        results.append({
            'problem_idx': idx,
            'is_correct': is_correct,
            'steps': len(best_steps),
            'search_time': mcts.stats['search_time'][-1],
            'nodes_expanded': mcts.stats['total_nodes_expanded'][-1],
            'predicted': predicted,
            'ground_truth': ground_truth
        })

        print(f"Result: {'✅' if is_correct else '❌'} | Pred: {predicted} | GT: {ground_truth}")

    results_df = pd.DataFrame(results)
    results_df.to_csv('inference_results.csv', index=False)
    print("\nInference Complete. Results saved to inference_results.csv")
    print(f"Accuracy: {results_df['is_correct'].mean():.2%}")

if __name__ == "__main__":
    main()
