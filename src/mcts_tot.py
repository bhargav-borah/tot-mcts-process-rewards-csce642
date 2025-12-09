import math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import json
from typing import List, Tuple, Optional, Dict
from dataclasses import dataclass, field
from collections import defaultdict
import time

@dataclass
class MCTSNode:
    problem: str
    reasoning_steps: List[Tuple[str, bool]]
    parent: Optional['MCTSNode'] = None
    children: List['MCTSNode'] = field(default_factory=list)

    visit_count: int = 0
    total_reward: float = 0.0
    prior_prob: float = 1.0  

    _log_likelihood: Optional[float] = None 
    _is_terminal: Optional[bool] = None
    _state_embedding: Optional[torch.Tensor] = None

    def __hash__(self):
        return id(self)

    @property
    def is_terminal(self) -> bool:
        if self._is_terminal is None:
            self._is_terminal = (
                len(self.reasoning_steps) > 0 and
                self.reasoning_steps[-1][1]
            )
        return self._is_terminal

    @property
    def q_value(self) -> float:
        if self.visit_count == 0:
            return 0.0
        return self.total_reward / self.visit_count

    def ucb_score(self, c_puct: float = 1.4) -> float:
        if self.parent is None:
            return float('inf')

        exploration_term = (
            c_puct * self.prior_prob *
            math.sqrt(self.parent.visit_count) / (1 + self.visit_count)
        )
        return self.q_value + exploration_term

    def get_reasoning_text(self) -> str:
        if not self.reasoning_steps:
            return "None"
        return "\n".join([f"{step} [is_final: {is_fin}]"
                         for step, is_fin in self.reasoning_steps])


class PolicyNetwork(nn.Module):

    def __init__(self, embedding_dim: int = 1536, hidden_dim: int = 256): 
        super().__init__()

        self.policy_net = nn.Sequential(
            nn.Linear(embedding_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.LayerNorm(hidden_dim // 2),
            nn.ReLU(),
            nn.Linear(hidden_dim // 2, 1),  
        )

    def forward(self, state_embedding: torch.Tensor) -> torch.Tensor:
        if state_embedding.dim() == 1:
            state_embedding = state_embedding.unsqueeze(0)

        state_embedding = F.normalize(state_embedding, p=2, dim=-1)

        policy_logit = self.policy_net(state_embedding)
        return policy_logit.squeeze(-1)

    def get_action_probs(self, state_embeddings: List[torch.Tensor],
                         temperature: float = 1.0) -> torch.Tensor:
        if not state_embeddings:
            return torch.tensor([])

        embeddings = torch.stack(state_embeddings)
        policy_logits = self.forward(embeddings)
        probs = F.softmax(policy_logits / temperature, dim=0)

        return probs


class TreeOfThoughtMCTS:

    def __init__(
        self,
        model,
        tokenizer,
        policy_net: Optional[PolicyNetwork] = None,
        n_simulations: int = 50,
        max_depth: int = 12,
        c_puct: float = 1.4,
        n_branches: int = 3,
        temperature: float = 0.7,
        gamma: float = 0.99,
        device: str = 'cuda' if torch.cuda.is_available() else 'cpu',
        embedding_dim: Optional[int] = None,
        process_reward_type: str = "self_critic",
        process_reward_scale: float = 0.1,
        terminal_reward_correct: float = 10.0,
        terminal_reward_incorrect: float = -5.0,
        terminal_reward_complete: float = -1.0,
        buffer_capacity: int = 10000,
        per_alpha: float = 0.6,
        per_beta: float = 0.4,
        per_epsilon: float = 1e-6,
    ):
        self.model = model
        self.tokenizer = tokenizer
        self.n_simulations = n_simulations
        self.max_depth = max_depth
        self.c_puct = c_puct
        self.n_branches = n_branches
        self.temperature = temperature
        self.gamma = gamma
        self.device = device

        self.process_reward_type = process_reward_type
        self.process_reward_scale = process_reward_scale
        self.terminal_reward_correct = terminal_reward_correct
        self.terminal_reward_incorrect = terminal_reward_incorrect
        self.terminal_reward_complete = terminal_reward_complete

        if embedding_dim is None:
            embedding_dim = self._detect_embedding_dim()
        self.embedding_dim = embedding_dim

        if policy_net is None:
            self.policy_net = PolicyNetwork(embedding_dim=embedding_dim).to(device)
        else:
            self.policy_net = policy_net.to(device)

        self.training_examples = []
        self.replay_buffer = []  
        self.buffer_capacity = buffer_capacity

        self.per_alpha = per_alpha
        self.per_beta = per_beta
        self.per_epsilon = per_epsilon

        self.stats = defaultdict(list)
        self._init_stats()

    def _init_stats(self):
        keys = [
            'problem_idx', 'problem_text', 'ground_truth', 'predicted_answer', 'is_correct',
            'num_reasoning_steps', 'search_time', 'best_q_value', 'total_nodes_expanded',
            'avg_branching_factor', 'step_rewards', 'step_log_likelihoods', 'terminal_reward',
            'reached_terminal', 'tree_depth', 'tree_width', 'total_visits',
            'training_iteration', 'policy_loss_per_epoch', 'training_examples_collected',
            'cumulative_accuracy', 'rolling_accuracy_window', 'avg_search_time', 'avg_steps_to_solution',
            'best_reasoning_trace', 'timestamp', 'replay_buffer_size', 'config'
        ]
        for key in keys:
            self.stats[key] = []

        self.stats['config'].append({
            'n_simulations': self.n_simulations,
            'max_depth': self.max_depth,
            'c_puct': self.c_puct,
            'n_branches': self.n_branches,
            'temperature': self.temperature,
            'gamma': self.gamma,
            'process_reward_type': self.process_reward_type,
            'process_reward_scale': self.process_reward_scale,
            'terminal_reward_correct': self.terminal_reward_correct,
            'terminal_reward_incorrect': self.terminal_reward_incorrect,
            'terminal_reward_complete': self.terminal_reward_complete,
            'buffer_capacity': self.buffer_capacity,
            'embedding_dim': self.embedding_dim
        })

    def _detect_embedding_dim(self) -> int:
        test_text = "test"
        tokens = self.tokenizer(test_text, return_tensors="pt").to(self.model.device)

        with torch.no_grad():
            outputs = self.model(**tokens, output_hidden_states=True)
            embedding_dim = outputs.hidden_states[-1].shape[-1]

        print(f"Detected embedding dimension: {embedding_dim}")
        return embedding_dim

    def search(self, problem: str, ground_truth_answer: Optional[str] = None,
               collect_training_data: bool = True, problem_idx: Optional[int] = None) -> Tuple[List[Tuple[str, bool]], float]:
        start_time = time.time()

        root = MCTSNode(problem=problem, reasoning_steps=[])

        self.ground_truth_answer = ground_truth_answer

        nodes_expanded = 0

        for sim in range(self.n_simulations):
            node = self._select(root)

            if not node.is_terminal and node.visit_count > 0:
                node = self._expand(node)
                nodes_expanded += self.n_branches

            reward = self._simulate(node)
            self._backpropagate(node, reward)

        search_time = time.time() - start_time

        if collect_training_data:
            self.collect_training_data(root)

        best_leaf = self._get_best_leaf(root)
        best_steps = best_leaf.reasoning_steps
        best_q_value = best_leaf.q_value

        tree_stats = self._calculate_tree_statistics(root)

        predicted_answer = None
        if best_steps and best_steps[-1][1]:
            predicted_answer = self._extract_answer(best_steps[-1][0])

        if predicted_answer is None and best_steps:
            predicted_answer = self._extract_answer(best_steps[-1][0])
            if predicted_answer is None:
                for step, is_final in reversed(best_steps):
                    pred = self._extract_answer(step)
                    if pred is not None:
                        predicted_answer = pred
                        break

        is_correct = False
        if ground_truth_answer is not None and predicted_answer is not None:
            ground_truth = self._extract_answer(ground_truth_answer)
            if ground_truth is not None:
                is_correct = (predicted_answer == ground_truth)

        terminal_reward = self._calculate_terminal_reward(best_leaf)

        step_rewards = []
        step_log_likelihoods = []
        total_path_reward = 0.0 

        for i, (step, is_final) in enumerate(best_steps):
            partial_steps = best_steps[:i+1]
            reasoning_text = "\n".join([s for s, _ in partial_steps])
            log_lik = self._calculate_log_likelihood(reasoning_text)

            step_tokens = self.tokenizer.encode(step, add_special_tokens=False)
            n_tokens = len(step_tokens)
            normalized_log_lik = log_lik / max(n_tokens, 1)

            step_log_likelihoods.append(normalized_log_lik)

            step_reward = self._calculate_step_reward(
                problem, best_steps[:i], step, normalized_log_lik
            )
            step_rewards.append(step_reward)

            total_path_reward += (self.gamma ** i) * step_reward

        total_path_reward += (self.gamma ** len(best_steps)) * terminal_reward

        self.stats['problem_idx'].append(problem_idx)
        self.stats['problem_text'].append(problem)
        self.stats['ground_truth'].append(ground_truth_answer)
        self.stats['predicted_answer'].append(predicted_answer)
        self.stats['is_correct'].append(is_correct)
        self.stats['num_reasoning_steps'].append(len(best_steps))
        self.stats['search_time'].append(search_time)
        self.stats['best_q_value'].append(best_q_value)
        self.stats['total_nodes_expanded'].append(nodes_expanded)
        self.stats['avg_branching_factor'].append(tree_stats['avg_branching_factor'])
        self.stats['step_rewards'].append(step_rewards)
        self.stats['step_log_likelihoods'].append(step_log_likelihoods)
        self.stats['terminal_reward'].append(terminal_reward)
        self.stats['reached_terminal'].append(best_leaf.is_terminal)
        self.stats['tree_depth'].append(tree_stats['max_depth'])
        self.stats['tree_width'].append(tree_stats['max_width'])
        self.stats['total_visits'].append(tree_stats['total_visits'])

        best_trace_text = "\n".join([f"{s} [final={f}]" for s, f in best_steps])
        self.stats['best_reasoning_trace'].append(best_trace_text)
        self.stats['timestamp'].append(time.time())
        self.stats['replay_buffer_size'].append(len(self.replay_buffer))

        self._update_aggregate_stats()

        return best_steps, total_path_reward

    def _select(self, node: MCTSNode) -> MCTSNode:
        while node.children and not node.is_terminal:
            node = max(node.children, key=lambda n: n.ucb_score(self.c_puct))
        return node

    def _expand(self, node: MCTSNode) -> MCTSNode:
        if node.is_terminal or len(node.reasoning_steps) >= self.max_depth:
            return node

        candidates = self._generate_candidates(node)

        candidate_embeddings = []
        for step_text, is_final, log_prob in candidates:
            embedding = self._get_state_embedding(node.problem,
                                                  node.reasoning_steps + [(step_text, is_final)])
            candidate_embeddings.append(embedding)

        with torch.no_grad():
            policy_probs = self.policy_net.get_action_probs(
                candidate_embeddings,
                temperature=1.0
            ).cpu().numpy()

        if node.parent is None:
            epsilon = 0.25
            alpha = 1.0
            noise = np.random.dirichlet([alpha] * len(candidates))
            policy_probs = (1 - epsilon) * policy_probs + epsilon * noise

        for idx, (step_text, is_final, log_prob) in enumerate(candidates):
            child = MCTSNode(
                problem=node.problem,
                reasoning_steps=node.reasoning_steps + [(step_text, is_final)],
                parent=node,
                prior_prob=float(policy_probs[idx]),
                _state_embedding=candidate_embeddings[idx],
                _log_likelihood=log_prob
            )
            node.children.append(child)

        if node.children:
            return node.children[0]
        return node

    def _generate_candidates(self, node: MCTSNode) -> List[Tuple[str, bool, float]]:
        candidates = []
        for _ in range(self.n_branches):
            result = self._generate_next_step(
                node.problem,
                node.reasoning_steps,
                temperature=self.temperature
            )

            step_text = result.get('next_step', '')
            is_final = result.get('is_final', False)

            if not step_text:
                continue

            full_reasoning = node.get_reasoning_text() + f"\n{step_text}"
            log_likelihood = self._calculate_log_likelihood(full_reasoning)

            step_tokens = self.tokenizer.encode(step_text, add_special_tokens=False)
            n_tokens = len(step_tokens)
            normalized_log_likelihood = log_likelihood / max(n_tokens, 1)

            candidates.append((step_text, is_final, normalized_log_likelihood))

        candidates.sort(key=lambda x: x[2], reverse=True)
        return candidates

    def _calculate_verification_score(self, problem: str, prev_steps: List[Tuple[str, bool]], current_step: str) -> float:
        prev_text = "\n".join([f"{s}" for s, _ in prev_steps])
        prompt = (
            f"Question: {problem}\n"
            f"Context: {prev_text}\n"
            f"Step: {current_step}\n"
            f"Verification: Is the step above mathematically correct? Answer Yes or No:\n"
            f"Answer:"
        )

        input_ids = self.tokenizer.encode(prompt, return_tensors="pt").to(self.model.device)

        with torch.no_grad():
            outputs = self.model(input_ids)
            next_token_logits = outputs.logits[0, -1, :]

        yes_ids = [
            self.tokenizer.encode("Yes", add_special_tokens=False)[0],
            self.tokenizer.encode("yes", add_special_tokens=False)[0]
        ]
        no_ids = [
            self.tokenizer.encode("No", add_special_tokens=False)[0],
            self.tokenizer.encode("no", add_special_tokens=False)[0]
        ]

        yes_logit = max([next_token_logits[i] for i in yes_ids])
        no_logit = max([next_token_logits[i] for i in no_ids])

        probs = torch.softmax(torch.tensor([yes_logit, no_logit]), dim=0)

        return float(probs[0])

    def _check_math_errors(self, text: str) -> float:
        import re
        pattern = r"(-?\d+(?:\.\d+)?)\s*([\+\-\*\/])\s*(-?\d+(?:\.\d+)?)\s*=\s*(-?\d+(?:\.\d+)?)"
        matches = re.findall(pattern, text)

        if not matches:
            return 0.0

        score = 0.0
        count = 0
        for n1, op, n2, res in matches:
            try:
                v1, v2, target = float(n1), float(n2), float(res)
                if op == '+': actual = v1 + v2
                elif op == '-': actual = v1 - v2
                elif op == '*': actual = v1 * v2
                elif op == '/':
                    if v2 == 0: continue
                    actual = v1 / v2

                if abs(actual - target) < 1e-3:
                    score += 1.0
                else:
                    score -= 1.0
                count += 1
            except:
                continue

        return score / count if count > 0 else 0.0

    def _calculate_step_reward(self, problem: str, prev_steps: List[Tuple[str, bool]], step_text: str, log_likelihood: Optional[float] = None) -> float:
        if self.process_reward_type == "none":
            return 0.0

        if self.process_reward_type == "log_likelihood":
            if log_likelihood is None:
                full_reasoning = "\n".join([s for s, _ in prev_steps]) + f"\n{step_text}" if prev_steps else step_text
                log_lik = self._calculate_log_likelihood(full_reasoning)
                step_tokens = self.tokenizer.encode(step_text, add_special_tokens=False)
                log_likelihood = log_lik / max(len(step_tokens), 1)
            return log_likelihood * self.process_reward_scale

        if self.process_reward_type == "self_critic":
            critic_score = self._calculate_verification_score(problem, prev_steps, step_text)

            return critic_score * self.process_reward_scale

        return 0.0

    def _simulate(self, node: MCTSNode) -> float:
        current_node = node
        depth = len(current_node.reasoning_steps)
        total_reward = 0.0
        discount = 1.0

        while not current_node.is_terminal and depth < self.max_depth:
            result = self._generate_next_step(
                current_node.problem,
                current_node.reasoning_steps,
                temperature=self.temperature
            )

            step_text = result.get('next_step', '')
            is_final = result.get('is_final', False)

            if not step_text:
                break

            full_reasoning = current_node.get_reasoning_text() + f"\n{step_text}"
            log_likelihood = self._calculate_log_likelihood(full_reasoning)
            step_tokens = self.tokenizer.encode(step_text, add_special_tokens=False)
            n_tokens = len(step_tokens)
            normalized_log_likelihood = log_likelihood / max(n_tokens, 1)

            step_reward = self._calculate_step_reward(
                current_node.problem, current_node.reasoning_steps, step_text, normalized_log_likelihood
            )

            total_reward += discount * step_reward
            discount *= self.gamma

            current_node = MCTSNode(
                problem=current_node.problem,
                reasoning_steps=current_node.reasoning_steps + [(step_text, is_final)],
                parent=current_node
            )
            depth += 1

        if current_node.is_terminal:
            terminal_bonus = self._calculate_terminal_reward(current_node)
            total_reward += discount * terminal_bonus
        else:
            total_reward += discount * self.terminal_reward_incorrect

        return total_reward

    def _calculate_terminal_reward(self, node: MCTSNode) -> float:
        if not node.is_terminal or not node.reasoning_steps:
            return self.terminal_reward_incorrect

        final_step = node.reasoning_steps[-1][0]
        predicted_answer = self._extract_answer(final_step)

        if predicted_answer is None:
            return self.terminal_reward_incorrect

        if self.ground_truth_answer is not None:
            ground_truth = self._extract_answer(self.ground_truth_answer)
            if ground_truth is not None:
                if predicted_answer == ground_truth:
                    return self.terminal_reward_correct
                else:
                    return self.terminal_reward_incorrect

            return self.terminal_reward_incorrect

        return self.terminal_reward_complete

    def _extract_answer(self, text) -> Optional[int]:
        if isinstance(text, int):
            return text
        if not isinstance(text, str):
            try:
                return int(text)
            except (ValueError, TypeError):
                return None

        if "####" not in text:
            return None

        parts = text.split("####")
        if len(parts) < 2:
            return None

        answer_text = parts[1].strip()
        import re
        match = re.search(r'-?\d+\.?\d*', answer_text)
        if match:
            try:
                return int(float(match.group()))
            except (ValueError, TypeError):
                return None
        return None

    def _backpropagate(self, node: MCTSNode, reward: float):
        while node is not None:
            node.visit_count += 1
            node.total_reward += reward
            node = node.parent

    def _get_best_leaf(self, root: MCTSNode) -> MCTSNode:
        def get_all_leaves(node):
            if not node.children:
                return [node]
            leaves = []
            for child in node.children:
                leaves.extend(get_all_leaves(child))
            return leaves

        leaves = get_all_leaves(root)

        visited_leaves = [n for n in leaves if n.visit_count > 0]
        if not visited_leaves:
            visited_leaves = leaves

        terminal_leaves = [n for n in visited_leaves if n.is_terminal]
        if terminal_leaves:
            return max(terminal_leaves, key=lambda n: n.q_value)
        return max(visited_leaves, key=lambda n: n.q_value)

    def _calculate_tree_statistics(self, root: MCTSNode) -> Dict:
        stats = {
            'max_depth': 0, 'max_width': 0, 'total_visits': 0,
            'total_nodes': 0, 'avg_branching_factor': 0.0,
        }
        from collections import deque
        queue = deque([(root, 0)])
        level_widths = {}
        total_children = 0
        nodes_with_children = 0

        while queue:
            node, depth = queue.popleft()
            stats['total_nodes'] += 1
            stats['total_visits'] += node.visit_count
            stats['max_depth'] = max(stats['max_depth'], depth)
            level_widths[depth] = level_widths.get(depth, 0) + 1
            if node.children:
                total_children += len(node.children)
                nodes_with_children += 1
                for child in node.children:
                    queue.append((child, depth + 1))

        stats['max_width'] = max(level_widths.values()) if level_widths else 0
        stats['avg_branching_factor'] = (total_children / nodes_with_children) if nodes_with_children > 0 else 0.0
        return stats

    def _update_aggregate_stats(self):
        n_problems = len(self.stats['is_correct'])
        if n_problems == 0: return

        correct_count = sum(self.stats['is_correct'])
        cumulative_acc = correct_count / n_problems
        self.stats['cumulative_accuracy'].append(cumulative_acc)

        window_size = 20
        if n_problems >= window_size:
            recent_correct = sum(self.stats['is_correct'][-window_size:])
            rolling_acc = recent_correct / window_size
        else:
            rolling_acc = cumulative_acc
        self.stats['rolling_accuracy_window'].append(rolling_acc)

        avg_time = sum(self.stats['search_time']) / n_problems
        self.stats['avg_search_time'].append(avg_time)

        avg_steps = sum(self.stats['num_reasoning_steps']) / n_problems
        self.stats['avg_steps_to_solution'].append(avg_steps)

    def _generate_next_step(self, problem: str, prev_steps: List[Tuple[str, bool]],
                           temperature: float = 0.7) -> Dict:
        prev_text = "\n".join([f"{step} [is_final: {is_fin}]"
                              for step, is_fin in prev_steps]) if prev_steps else "None"

        input_text = f"### Input:\nMath Problem: {problem}\nReasoning so far:\n{prev_text}\n\nGenerate the next reasoning step:\n\n### Output:\n"
        inputs = self.tokenizer(input_text, return_tensors='pt').to(self.model.device)

        outputs = self.model.generate(
            **inputs,
            max_new_tokens=150,
            temperature=temperature,
            do_sample=True,
            top_p=0.9,
            repetition_penalty=1.2,
            pad_token_id=self.tokenizer.pad_token_id,
            eos_token_id=self.tokenizer.eos_token_id,
        )

        generated_text = self.tokenizer.decode(outputs[0], skip_special_tokens=True)
        if "### Output:" in generated_text:
            generated_output = generated_text.split("### Output:")[-1].strip()
        else:
            generated_output = generated_text[len(input_text):].strip()

        try:
            result = json.loads(generated_output)
            if "####" in result.get("next_step", ""):
                result["is_final"] = True
            return result
        except json.JSONDecodeError:
            next_step = generated_output
            is_final = "####" in generated_output
            return {"next_step": next_step, "is_final": is_final}

    def _calculate_log_likelihood(self, text: str) -> float:
        tokens = self.tokenizer.encode(text, return_tensors="pt").to(self.model.device)
        with torch.no_grad():
            outputs = self.model(tokens, labels=tokens)
            total_log_likelihood = -outputs.loss.item() * (tokens.shape[1] - 1)
        return total_log_likelihood

    def _get_state_embedding(self, problem: str, reasoning_steps: List[Tuple[str, bool]]) -> torch.Tensor:
        reasoning_text = "\n".join([f"{step}" for step, _ in reasoning_steps]) if reasoning_steps else ""
        full_text = f"Problem: {problem}\nReasoning: {reasoning_text}"

        tokens = self.tokenizer(full_text, return_tensors="pt",
                               truncation=True, max_length=512).to(self.model.device)

        with torch.no_grad():
            outputs = self.model(**tokens, output_hidden_states=True)
            hidden_states = outputs.hidden_states[-1]
            embedding = hidden_states[:, -1, :].squeeze(0)

        return embedding.to(self.device).float()

    def collect_training_data(self, root: MCTSNode):
        def collect_from_node(node: MCTSNode):
            if not node.children:
                return

            if node._state_embedding is None:
                state_emb = self._get_state_embedding(node.problem, node.reasoning_steps)
            else:
                state_emb = node._state_embedding

            visit_counts = np.array([child.visit_count for child in node.children])
            if visit_counts.sum() > 0:
                visit_counts_sharpened = np.power(visit_counts, 3.0)
                improved_policy = visit_counts_sharpened / visit_counts_sharpened.sum()

                self.training_examples.append({
                    'state_embedding': state_emb,
                    'improved_policy': improved_policy,
                    'children_embeddings': [child._state_embedding if child._state_embedding is not None
                                          else self._get_state_embedding(child.problem, child.reasoning_steps)
                                          for child in node.children],
                })

            for child in node.children:
                collect_from_node(child)

        collect_from_node(root)

    def train_policy_net(self, optimizer: torch.optim.Optimizer,
                         batch_size: int = 32, epochs: int = 5):
        self.replay_buffer.extend(self.training_examples)
        self.training_examples = []  

        if len(self.replay_buffer) > self.buffer_capacity:
            self.replay_buffer = self.replay_buffer[-self.buffer_capacity:]

        if len(self.replay_buffer) < batch_size:
            print(f"Not enough data in buffer ({len(self.replay_buffer)}) to train.")
            return

        print(f"Training on {len(self.replay_buffer)} examples (Uniform Sampling)...")

        self.policy_net.train()
        training_iter = len(self.stats['training_iteration'])
        self.stats['training_iteration'].append(training_iter)
        self.stats['training_examples_collected'].append(len(self.replay_buffer))

        epoch_losses = []
        import random

        for epoch in range(epochs):
            indices = list(range(len(self.replay_buffer)))
            random.shuffle(indices)

            total_loss = 0.0
            num_batches = 0
            total_target_sharpness = 0.0 

            for i in range(0, len(indices), batch_size):
                batch_indices = indices[i:i + batch_size]
                if len(batch_indices) < 4: 
                    continue

                batch = [self.replay_buffer[idx] for idx in batch_indices]
                num_batches += 1

                losses = []
                for example in batch:
                    target_policy = torch.tensor(example['improved_policy'],
                                                dtype=torch.float32).to(self.device)

                    total_target_sharpness += target_policy.max().item()

                    children_embs = [emb.to(self.device) for emb in example['children_embeddings']]
                    pred_probs = self.policy_net.get_action_probs(children_embs, temperature=1.0)

                    policy_loss = -(target_policy * torch.log(pred_probs + 1e-8)).sum()
                    losses.append(policy_loss)

                batch_losses = torch.stack(losses)
                batch_loss = batch_losses.mean()

                optimizer.zero_grad()
                batch_loss.backward()

                torch.nn.utils.clip_grad_norm_(self.policy_net.parameters(), max_norm=1.0)

                optimizer.step()

                total_loss += batch_loss.item()

            avg_loss = total_loss / num_batches if num_batches > 0 else 0
            avg_sharpness = total_target_sharpness / (num_batches * batch_size) if num_batches > 0 else 0

            epoch_losses.append(avg_loss)
            print(f"Epoch {epoch+1}/{epochs} - Loss: {avg_loss:.4f} | Avg Target MaxProb: {avg_sharpness:.2f}")

        self.stats['policy_loss_per_epoch'].append(epoch_losses)
        self.policy_net.eval()

    def save_statistics(self, filepath: str):
        import json
        import pickle
        stats_to_save = {}
        for key, value in self.stats.items():
            if isinstance(value, list):
                if value and isinstance(value[0], list):
                    stats_to_save[key] = [[float(x) if isinstance(x, (np.floating, np.integer)) else x
                                          for x in sublist] for sublist in value]
                else:
                    stats_to_save[key] = [float(x) if isinstance(x, (np.floating, np.integer)) else x
                                         for x in value]
            else:
                stats_to_save[key] = value

        with open(filepath + '.pkl', 'wb') as f:
            pickle.dump(stats_to_save, f)
        with open(filepath + '.json', 'w') as f:
            json.dump(stats_to_save, f, indent=2)
        print(f"Statistics saved to {filepath}.pkl and {filepath}.json")

    def save_policy_model(self, filepath: str, optimizer: Optional[torch.optim.Optimizer] = None):
        if optimizer is not None:
            state = {
                'model_state_dict': self.policy_net.state_dict(),
                'optimizer_state_dict': optimizer.state_dict()
            }
            torch.save(state, filepath)
            print(f"Policy network and optimizer state saved to {filepath}")
        else:
            torch.save(self.policy_net.state_dict(), filepath)
            print(f"Policy network weights saved to {filepath}")

    def log_last_problem_to_jsonl(self, filepath: str):
        if not self.stats['problem_idx']:
            return

        import json

        problem_keys = [
            'problem_idx', 'problem_text', 'ground_truth', 'predicted_answer', 'is_correct',
            'num_reasoning_steps', 'search_time', 'best_q_value', 'total_nodes_expanded',
            'avg_branching_factor', 'step_rewards', 'step_log_likelihoods', 'terminal_reward',
            'reached_terminal', 'tree_depth', 'tree_width', 'total_visits',
            'cumulative_accuracy', 'rolling_accuracy_window', 'avg_search_time', 'avg_steps_to_solution',
            'best_reasoning_trace', 'timestamp', 'replay_buffer_size'
        ]

        entry = {}
        for key in problem_keys:
            if key in self.stats and self.stats[key]:
                val = self.stats[key][-1]
                if isinstance(val, (np.integer, np.floating)):
                    val = float(val) if isinstance(val, np.floating) else int(val)
                elif isinstance(val, list):
                     val = [float(x) if isinstance(x, (np.floating, np.integer)) else x for x in val]
                entry[key] = val

        with open(filepath, 'a') as f:
            f.write(json.dumps(entry) + '\n')

    def get_summary_statistics(self) -> Dict:
        n_problems = len(self.stats['is_correct'])
        if n_problems == 0: return {}
        summary = {
            'total_problems': n_problems,
            'overall_accuracy': sum(self.stats['is_correct']) / n_problems,
            'avg_reasoning_steps': sum(self.stats['num_reasoning_steps']) / n_problems,
            'avg_search_time': sum(self.stats['search_time']) / n_problems,
            'avg_q_value': sum(self.stats['best_q_value']) / n_problems,
            'terminal_reached_rate': sum(self.stats['reached_terminal']) / n_problems,
            'avg_tree_depth': sum(self.stats['tree_depth']) / n_problems,
            'avg_tree_width': sum(self.stats['tree_width']) / n_problems,
            'total_training_iterations': len(self.stats['training_iteration']),
        }
        return summary

    def print_summary(self):
        summary = self.get_summary_statistics()
        print("\n" + "="*60)
        print("MCTS TRAINING SUMMARY")
        print("="*60)
        for key, value in summary.items():
            if isinstance(value, float):
                print(f"{key:.<40} {value:.4f}")
            else:
                print(f"{key:.<40} {value}")
        print("="*60 + "\n")
