"""
Process supervision reward module for mapping step-level rewards to token-level rewards for PPO training.
"""

import re
import numpy as np
import torch
from typing import List, Dict, Tuple, Optional

class ProcessSupervisionRewardMapper:
    """Reward mapper for process supervision."""
    
    def __init__(self, tokenizer, debug: bool = False):
        """
        Initialize the reward mapper.
        
        Args:
            tokenizer: HuggingFace tokenizer
            debug: Whether to log debug information
        """
        self.tokenizer = tokenizer
        self.debug = debug
        
        # 
        self.step_pattern = re.compile(r'Step\s+(\d+)\s*:', re.IGNORECASE)
        self.conclusion_pattern = re.compile(r'Conclusion\s*:', re.IGNORECASE)
    
    def map_step_scores_to_tokens(
        self,
        step_scores: List[Dict],
        generated_text: str,
        prompt_len: int,
        completed_tensor: torch.Tensor,
        method: str = 'text_based'
    ) -> np.ndarray:
        """
        Map step-level rewards to token-level rewards.
        
        Args:
            step_scores: Score information for each step
            generated_text: Full generated text
            prompt_len: Length of the prompt in tokens
            completed_tensor: Full token sequence
            method: Mapping method ('text_based' or 'uniform')
                - 'text_based': based on Step markers in text (recommended)
                - 'uniform': evenly split generation tokens

        Returns:
            token_rewards: Reward array of shape (seq_len,)
        """
        seq_len = completed_tensor.size(0) if torch.is_tensor(completed_tensor) else len(completed_tensor)
        token_rewards = np.zeros(seq_len)
        
        if len(step_scores) == 0:
            return token_rewards
        
        try:
            if method == 'text_based':
                token_rewards = self._map_text_based(
                    step_scores, generated_text, prompt_len, completed_tensor
                )
            elif method == 'uniform':
                token_rewards = self._map_uniform(
                    step_scores, prompt_len, seq_len, completed_tensor
                )
            else:
                raise ValueError(f"Unknown method: {method}")
            
            if self.debug:
                self._print_debug_info(token_rewards, prompt_len)
            
            return token_rewards
            
        except Exception as e:
            # fallback to uniform mapping on error
            if self.debug:
                print(f"⚠️  Warning: Text-based mapping failed: {e}")
                print(f"   Falling back to uniform mapping")
            
            return self._map_uniform(step_scores, prompt_len, seq_len, completed_tensor)
    
    def _map_text_based(
        self,
        step_scores: List[Dict],
        generated_text: str,
        prompt_len: int,
        completed_tensor: torch.Tensor
    ) -> np.ndarray:
        """
        Map tokens based on Step markers in the generated text (simpler and more robust).
        
        Strategy:
        1. Locate character positions of Step markers in the original text
        2. Heuristically convert character positions to token positions
        3. Assign rewards for each step
        """
        seq_len = completed_tensor.size(0) if torch.is_tensor(completed_tensor) else len(completed_tensor)
        token_rewards = np.zeros(seq_len)
        
        # ====== Step 1: locate all Step and Conclusion positions in the text ======
        step_positions = []  # (step_num, char_start_pos)
        
        for match in self.step_pattern.finditer(generated_text):
            step_num = int(match.group(1))
            char_pos = match.start()
            step_positions.append((step_num, char_pos))
        
        # Locate the Conclusion position
        conclusion_match = self.conclusion_pattern.search(generated_text)
        conclusion_pos = conclusion_match.start() if conclusion_match else len(generated_text)
        
        if self.debug:
            print(f"\n[Text-based Mapping]")
            print(f"  Found {len(step_positions)} steps")
            print(f"  Conclusion at char position: {conclusion_pos}")
        
        # ====== Step 2: build character ranges for each Step ======
        step_char_ranges = []
        
        for i, (step_num, char_start) in enumerate(step_positions):
            # Step, conclusion
            if i + 1 < len(step_positions):
                char_end = step_positions[i + 1][1]
            else:
                char_end = conclusion_pos
            
            step_char_ranges.append((step_num, char_start, char_end))
        
        if self.debug:
            for step_num, char_start, char_end in step_char_ranges:
                text_snippet = generated_text[char_start:min(char_end, char_start+50)]
                print(f"  Step {step_num}: char[{char_start}:{char_end}] - {text_snippet}...")
        
        # ====== Step 3: convert character ranges to token ranges (heuristic) ======
        # Key: avoid encode->decode by using a ratio conversion
        
        # Get length of the generated portion
        if torch.is_tensor(completed_tensor):
            gen_tokens = completed_tensor[prompt_len:].cpu().numpy()
        else:
            gen_tokens = completed_tensor[prompt_len:]
        
        gen_text = self.tokenizer.decode(gen_tokens, skip_special_tokens=True)
        gen_len = len(gen_text)
        
        if gen_len == 0:
            return token_rewards
        
        # Build a character-to-token position mapping heuristically
        char_to_token_ratio = len(gen_tokens) / max(gen_len, 1)
        
        # ====== Step 4: assign rewards for each Step ======
        for i, (step_num, char_start, char_end) in enumerate(step_char_ranges):
            # 
            gen_char_start = max(0, char_start - (len(generated_text) - len(gen_text)))
            gen_char_end = max(0, char_end - (len(generated_text) - len(gen_text)))
            
            # token
            token_start = int(gen_char_start * char_to_token_ratio)
            token_end = int(gen_char_end * char_to_token_ratio)
            
            # 
            abs_token_start = prompt_len + token_start
            abs_token_end = prompt_len + token_end
            
            # 
            abs_token_start = max(prompt_len, min(abs_token_start, seq_len))
            abs_token_end = max(abs_token_start, min(abs_token_end, seq_len))
            
            # 
            if i < len(step_scores):
                step_reward = step_scores[i]['score']
                if abs_token_start < abs_token_end:
                    token_rewards[abs_token_start:abs_token_end] = step_reward
                    
                    if self.debug:
                        print(f"  Mapped Step {step_num}: token[{abs_token_start}:{abs_token_end}) = {step_reward:.4f}")
        
        return token_rewards
    
    def _map_uniform(
        self,
        step_scores: List[Dict],
        prompt_len: int,
        seq_len: int,
        completed_tensor: torch.Tensor
    ) -> np.ndarray:
        """
        Uniform fallback mapping for step scores.

        Args:
            step_scores: List of step-level score dictionaries.
            prompt_len: Number of prompt tokens.
            seq_len: Total token sequence length.
            completed_tensor: Tokenized sequence tensor.

        Returns:
            np.ndarray: Token-level reward array.
        """
        token_rewards = np.zeros(seq_len)
        
        # 
        gen_len = seq_len - prompt_len
        
        if gen_len <= 0 or len(step_scores) == 0:
            return token_rewards
        
        # token
        step_len = gen_len // len(step_scores)
        
        if self.debug:
            print(f"\n[Uniform Mapping]")
            print(f"  Generation length: {gen_len} tokens")
            print(f"  Number of steps: {len(step_scores)}")
            print(f"  Token per step: {step_len}")
        
        # 
        for i, step_info in enumerate(step_scores):
            step_start = prompt_len + i * step_len
            
            # stepsequence
            if i == len(step_scores) - 1:
                step_end = seq_len
            else:
                step_end = prompt_len + (i + 1) * step_len
            
            step_reward = step_info['score']
            token_rewards[step_start:step_end] = step_reward
            
            if self.debug:
                print(f"  Step {i+1}: token[{step_start}:{step_end}) = {step_reward:.4f}")
        
        return token_rewards
    
    def _print_debug_info(self, token_rewards: np.ndarray, prompt_len: int):
        """"""
        print(f"\n[Reward Mapping Summary]")
        print(f"  Total tokens: {len(token_rewards)}")
        print(f"  Prompt tokens: {prompt_len}")
        print(f"  Generation tokens: {len(token_rewards) - prompt_len}")
        print(f"  Non-zero rewards: {np.count_nonzero(token_rewards)}")
        print(f"  Total reward: {np.sum(token_rewards):.4f}")
        print(f"  Reward range: [{np.min(token_rewards):.4f}, {np.max(token_rewards):.4f}]")


def create_reward_mapper(tokenizer, debug: bool = False) -> ProcessSupervisionRewardMapper:
    """Create a process supervision reward mapper."""
    return ProcessSupervisionRewardMapper(tokenizer, debug=debug)