import pandas as pd
import torch
from unsloth import FastLanguageModel
from src.mcts_tot import TreeOfThoughtMCTS
import os
import argparse

def parse_args():
    parser = argparse.ArgumentParser(description="Run MCTS Inference")
    
    parser.add_argument("--checkpoint_path", type=str, default="checkpoints/checkpoint-12500", help="Path to the LLM checkpoint")
    parser.add_argument("--policy_path", type=str, default="policy_network_final.pt", help="Path to the trained policy network")
    parser.add_argument("--test_data", type=str, default="data/gsm8k-subset/test.parquet", help="Path to test data parquet")
    parser.add_argument("--output_file", type=str, default="inference_results.csv", help="Output CSV file")
    
    parser.add_argument("--n_simulations", type=int, default=50, help="Number of MCTS simulations")
    parser.add_argument("--max_depth", type=int, default=12, help="Max depth")
    parser.add_argument("--n_branches", type=int, default=3, help="Branching factor")
    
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
        c_puct=1.5,                
        n_branches=args.n_branches,
        temperature=0.7,
        gamma=1.0,                 
        process_reward_type="self_critic", 
        process_reward_scale=0.5,  
        terminal_reward_correct=10.0,
        terminal_reward_incorrect=-5.0,
        terminal_reward_complete=-5.0,
        buffer_capacity=10000,
    )

    if os.path.exists(args.policy_path):
        print(f"Loading trained policy network from {args.policy_path}...")
        checkpoint = torch.load(args.policy_path, map_location=mcts.device)

        if isinstance(checkpoint, dict) and 'model_state_dict' in checkpoint:
            print("Loading model state from checkpoint dictionary...")
            mcts.policy_net.load_state_dict(checkpoint['model_state_dict'])
        else:
            mcts.policy_net.load_state_dict(checkpoint)

        mcts.policy_net.eval() 
    else:
        print(f"WARNING: {args.policy_path} not found. Running with initialized weights (random).")

    if not os.path.exists(args.test_data):
        print(f"Error: Test data not found at {args.test_data}")
        return

    test_subset = pd.read_parquet(args.test_data)
    print(f"Loaded {len(test_subset)} test examples.")

    results = []
    print(f"\n=== Running Inference on {len(test_subset)} Examples ===")

    for idx, row in test_subset.iterrows():
        problem = row['question']
        answer = row['answer']
        ground_truth = mcts._extract_answer(answer)

        print(f"\nTest Problem {idx+1}/{len(test_subset)}: {problem[:50]}...")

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
    results_df.to_csv(args.output_file, index=False)
    print(f"\nInference Complete. Results saved to {args.output_file}")
    print(f"Accuracy: {results_df['is_correct'].mean():.2%}")

if __name__ == "__main__":
    main()
