import re
import torch
import numpy as np
from typing import Set, Tuple

class ProcessSupervisionReward:
    """"""
    
    def __init__(self, weight_k0=0.5, weight_k1=0.3, weight_k2=0.2, 
                 enable_order_bonus=True, enable_coverage_penalty=True):
        self.weight_k0 = weight_k0
        self.weight_k1 = weight_k1
        self.weight_k2 = weight_k2
        self.enable_order_bonus = enable_order_bonus
        self.enable_coverage_penalty = enable_coverage_penalty
        
        # 
        self._identifier_pattern = re.compile(r'\b([a-zA-Z_][a-zA-Z0-9_]*)\b')
        self._arrow_pattern = re.compile(r'([a-zA-Z_][a-zA-Z0-9_]*)\s*->\s*([a-zA-Z_][a-zA-Z0-9_]*(?:\[[^\]]+\])?)')
        self._dot_pattern = re.compile(r'([a-zA-Z_][a-zA-Z0-9_]*)\s*\.\s*([a-zA-Z_][a-zA-Z0-9_]*(?:\([^)]*\))?)')
        self._func_call_pattern = re.compile(r'\b([a-zA-Z_][a-zA-Z0-9_]*)\s*\(')
        self._backtick_pattern = re.compile(r'`([^`]+)`')
        self._array_access_pattern = re.compile(r'([a-zA-Z_][a-zA-Z0-9_]*)\s*\[([^\]]+)\]')
        
    def extract_keywords_from_step(self, step_text: str, debug: bool = False) -> Set[str]:
        """
        Extract keywords from step text.

        Description:
        - Handles keyword extraction for process steps.
        - Covers code-like patterns and identifiers.

        Args:
            step_text: Text of a process step.
            debug: Whether to print debug output.

        Returns:
            Set[str]: The extracted keywords.
        """
        keywords = set()
        
        # 
        text_lower = step_text.lower()
        
        if debug:
            print(f"\n{'='*60}")
            print(f": {step_text[:100]}...")
            print(f"{'='*60}")
        
        # ====== 1:  ======
        backtick_matches = self._backtick_pattern.findall(text_lower)
        if debug and backtick_matches:
            print(f"\n[]  {len(backtick_matches)} :")
        
        for match in backtick_matches:
            # extract code-like tokens from backticks
            whole_and_parts = self._extract_whole_and_parts(match, debug=debug)
            keywords.update(whole_and_parts)
        
        # ====== 2: function calls ======
        func_matches = self._func_call_pattern.findall(text_lower)
        if debug and func_matches:
            print(f"\n[]  {len(func_matches)} function calls: {func_matches[:5]}")
        
        for func_name in func_matches:
            if self._is_valid_identifier(func_name):
                keywords.add(func_name)
        
        # ====== 3: (+) ======
        # : obj->member  obj->member[index]
        arrow_matches = self._arrow_pattern.findall(text_lower)
        if debug and arrow_matches:
            print(f"\n[]  {len(arrow_matches)} :")
        
        for obj, member_with_suffix in arrow_matches:
            # 
            whole_expr = f"{obj}->{member_with_suffix}"
            whole_normalized = self._normalize_expression(whole_expr)
            
            if debug:
                print(f"  : {whole_expr}")
                print(f"  : {whole_normalized}")
            
            # 
            keywords.add(whole_normalized)
            
            # 
            parts = self._extract_identifiers_from_expression(whole_expr)
            keywords.update(parts)
            
            if debug:
                print(f"  : {parts}")
        
        # ====== 4: (+) ======
        # : obj.member  obj.method()
        text_no_funcs = self._func_call_pattern.sub('', text_lower)
        dot_matches = self._dot_pattern.findall(text_no_funcs)
        if debug and dot_matches:
            print(f"\n[]  {len(dot_matches)} :")
        
        for obj, member_with_suffix in dot_matches:
            # 
            whole_expr = f"{obj}.{member_with_suffix}"
            whole_normalized = self._normalize_expression(whole_expr)
            
            if debug:
                print(f"  original: {whole_expr}")
                print(f"  normalized: {whole_normalized}")
            
            keywords.add(whole_normalized)
            
            parts = self._extract_identifiers_from_expression(whole_expr)
            keywords.update(parts)
            
            if debug:
                print(f"  identifiers: {parts}")
        
        # ====== 5: (+) ======
        array_matches = self._array_access_pattern.findall(text_lower)
        if debug and array_matches:
            print(f"\n[]  {len(array_matches)} :")
        
        for arr_name, index_expr in array_matches:
            # 
            whole_expr = f"{arr_name}[{index_expr}]"
            whole_normalized = self._normalize_expression(whole_expr)
            
            if debug:
                print(f"  : {whole_expr}")
                print(f"  : {whole_normalized}")
            
            # 
            keywords.add(whole_normalized)
            
            # 
            parts = self._extract_identifiers_from_expression(whole_expr)
            keywords.update(parts)
            
            if debug:
                print(f"  : {parts}")
        
        # ====== 6: () ======
        all_identifiers = self._identifier_pattern.findall(text_lower)
        if debug:
            print(f"\n[]  {len(all_identifiers)} ")
        
        for identifier in all_identifiers:
            if self._is_valid_identifier(identifier):
                keywords.add(identifier)
        
        # ======  ======
        keywords = self._filter_keywords(keywords)
        
        if debug:
            print(f"\n[]  {len(keywords)} :")
            # 
            whole_exprs = [k for k in keywords if any(op in k for op in ['->', '.', '[', '('])]
            atomic_ids = [k for k in keywords if k not in whole_exprs]
            print(f"   ({len(whole_exprs)}): {sorted(whole_exprs)[:5]}")
            print(f"   ({len(atomic_ids)}): {sorted(atomic_ids)[:10]}")
        
        return keywords
    
    def _extract_whole_and_parts(self, code: str, debug: bool = False) -> Set[str]:
        """
        
        
        : "pd->app_lock[OZ_APPID_USB]"
        : {'pd->app_lock[oz_appid_usb]', 'pd', 'app_lock', 'oz_appid_usb'}
        """
        keywords = set()
        
        # 1. ()
        normalized = self._normalize_expression(code)
        keywords.add(normalized)
        
        if debug:
            print(f"    : {code} → {normalized}")
        
        # 2. 
        parts = self._extract_identifiers_from_expression(code)
        keywords.update(parts)
        
        if debug:
            print(f"    : {parts}")
        
        return keywords
    
    def _normalize_expression(self, expr: str) -> str:
        """
        Normalize code-like expressions by removing whitespace and lowercasing.

        Supports:
        - arrow expressions ->
        - dotted expressions .
        - array accesses []
        - function calls ()
        """
        # 
        expr = re.sub(r'\s+', '', expr)
        
        # 
        expr = expr.lower()
        
        return expr
    
    def _extract_identifiers_from_expression(self, expr: str) -> Set[str]:
        """
        
        
        : "pd->app_lock[OZ_APPID_USB-1]"
        : {'pd', 'app_lock', 'oz_appid_usb'}
        """
        identifiers = set()
        
        # 
        matches = self._identifier_pattern.findall(expr.lower())
        
        for match in matches:
            if self._is_valid_identifier(match):
                identifiers.add(match)
        
        return identifiers
    
    def _is_valid_identifier(self, identifier: str) -> bool:
        """"""
        # 
        if len(identifier) < 2:
            return False
        
        # 
        if identifier.isdigit():
            return False
        
        # 
        if identifier in self._get_filter_words():
            return False
        
        return True
    
    def _filter_keywords(self, keywords: Set[str]) -> Set[str]:
        """"""
        filtered = set()
        filter_words = self._get_filter_words()
        
        for kw in keywords:
            # filter expressions and identifiers
            if any(op in kw for op in ['->', '.', '[', '(']):
                if re.search(r'[a-zA-Z_]', kw):
                    filtered.add(kw)
            elif len(kw) >= 2 and kw not in filter_words and not kw.isdigit():
                filtered.add(kw)
        
        return filtered
    
    def _get_filter_words(self) -> Set[str]:
        """"""
        return {
            # ===== C/C++  =====
            'void', 'int', 'char', 'float', 'double', 'long', 'short',
            'unsigned', 'signed', 'const', 'static', 'extern', 'auto',
            'register', 'volatile', 'struct', 'union', 'enum', 'typedef',
            'sizeof', 'return', 'if', 'else', 'switch', 'case', 'default',
            'while', 'do', 'for', 'break', 'continue', 'goto', 'true',
            'false', 'null', 'nullptr', 'class', 'public', 'private',
            'protected', 'virtual', 'friend', 'inline', 'template',
            
            # =====  =====
            'bool', 'size_t', 'ssize_t', 'uint8_t', 'uint16_t', 'uint32_t',
            'uint64_t', 'int8_t', 'int16_t', 'int32_t', 'int64_t',
            
            # =====  =====
            'the', 'a', 'an', 'is', 'are', 'was', 'were', 'to', 'and',
            'or', 'it', 'this', 'that', 'with', 'for', 'on', 'in', 'at',
            'by', 'be', 'been', 'have', 'has', 'had', 'do', 'does', 'did',
            'will', 'would', 'could', 'should', 'may', 'might', 'can',
            'of', 'from', 'as', 'but', 'not', 'no', 'yes', 'so', 'then',
            'than', 'when', 'where', 'which', 'who', 'whom', 'whose',
            
            # =====  =====
            'step', 'function', 'code', 'line', 'returns', 'checks',
            'calls', 'uses', 'takes', 'sets', 'gets', 'makes', 'gives',
            'acquires', 'releases', 'allocates', 'frees', 'initializes',
            'declares', 'defines', 'implements', 'invokes', 'triggers',
            'handles', 'processes', 'performs', 'executes', 'runs',
            'creates', 'destroys', 'opens', 'closes', 'reads', 'writes',
            
            # =====  =====
            'vulnerability', 'vulnerable', 'exploit', 'attack', 'secure',
            'insecure', 'safe', 'unsafe', 'risk', 'issue', 'problem',
            'error', 'warning', 'potential', 'possible', 'detected',
            'found', 'identified', 'discovered',
        }
    
    def compute_step_score(self, step_text, k0_keywords, k1_keywords, k2_keywords):
        """Compute the score for a single process step."""
        step_keywords = self.extract_keywords_from_step(step_text)
        
        # normalize keyword groups
        k0_keywords_normalized = self._normalize_keyword_set(k0_keywords)
        k1_keywords_normalized = self._normalize_keyword_set(k1_keywords)
        k2_keywords_normalized = self._normalize_keyword_set(k2_keywords)
        
        # 
        score_k0_per_keyword = self.weight_k0 / max(len(k0_keywords_normalized), 1)
        score_k1_per_keyword = self.weight_k1 / max(len(k1_keywords_normalized), 1)
        score_k2_per_keyword = self.weight_k2 / max(len(k2_keywords_normalized), 1)
        
        # 
        matched_k0 = step_keywords & k0_keywords_normalized
        matched_k1 = step_keywords & k1_keywords_normalized
        matched_k2 = step_keywords & k2_keywords_normalized
        
        score = 0.0
        score += len(matched_k0) * score_k0_per_keyword
        score += len(matched_k1) * score_k1_per_keyword
        score += len(matched_k2) * score_k2_per_keyword
        
        return score, {
            'matched_k0': matched_k0,
            'matched_k1': matched_k1,
            'matched_k2': matched_k2,
            'step_keywords': step_keywords,
        }
    
    def _normalize_keyword_set(self, keywords: Set[str]) -> Set[str]:
        """
        Normalize keyword sets and expand expression keywords.
        """
        normalized = set()
        
        for kw in keywords:
            kw_lower = kw.lower()
            
            # normalize compound keyword expressions
            if any(op in kw_lower for op in ['->', '.', '[', '(', '&', '|', '+', '-', '*', '/']):
                # 
                normalized.add(self._normalize_expression(kw_lower))
                
                # 
                parts = self._extract_identifiers_from_expression(kw_lower)
                normalized.update(parts)
            else:
                # 
                normalized.add(kw_lower)
        
        return normalized
    
    def compute_order_bonus(self, step_scores, k0_keywords, k1_keywords, k2_keywords):
        """
        :
        - K0()K1/K2,
        - 
        """
        if not self.enable_order_bonus:
            return 0.0
        
        # 
        if not k0_keywords or (not k1_keywords and not k2_keywords):
            return 0.0
        
        k0_first_appear = None
        k1_first_appear = None
        k2_first_appear = None
        
        for i, step_info in enumerate(step_scores):
            if len(step_info['matches']['matched_k0']) > 0 and k0_first_appear is None:
                k0_first_appear = i
            if len(step_info['matches']['matched_k1']) > 0 and k1_first_appear is None:
                k1_first_appear = i
            if len(step_info['matches']['matched_k2']) > 0 and k2_first_appear is None:
                k2_first_appear = i
        
        bonus = 0.0
        # K0K1
        if k0_first_appear is not None and k1_first_appear is not None:
            if k0_first_appear < k1_first_appear:
                bonus += 0.05
        
        # K0K2
        if k0_first_appear is not None and k2_first_appear is not None:
            if k0_first_appear < k2_first_appear:
                bonus += 0.05
        
        return bonus
    
    def compute_coverage_penalty(self, step_scores, k0_keywords, k1_keywords, k2_keywords):
        """
        :
        - K0,
        - 
        """
        if not self.enable_coverage_penalty:
            return 0.0
        
        if not k0_keywords:
            return 0.0
        
        # K0
        all_matched_k0 = set()
        for step_info in step_scores:
            all_matched_k0 |= step_info['matches']['matched_k0']
        
        # K0
        k0_coverage = len(all_matched_k0) / len(k0_keywords)
        
        # <50%,
        if k0_coverage < 0.5:
            penalty = -0.1 * (0.5 - k0_coverage)  # 0.05
            return penalty
        
        return 0.0
    
    def split_cot_into_steps(self, cot_text):
        """COTStep"""
        # 1:  "Step N:" 
        steps = re.split(r'Step \d+:', cot_text, flags=re.IGNORECASE)
        steps = [s.strip() for s in steps if s.strip()]
        
        # Step,
        if len(steps) <= 1:
            steps = re.split(r'[.!?]\s+', cot_text)
            steps = [s.strip() for s in steps if len(s.strip()) > 10]
        
        return steps
    
    def compute_trajectory_score(self, cot_text, k0_keywords, k1_keywords, k2_keywords):
        """COT"""
        # 
        steps = self.split_cot_into_steps(cot_text)
        
        if not steps:
            return 0.0, [], 0.0, 0.0
        
        # 
        step_scores = []
        total_score = 0.0
        
        for i, step_text in enumerate(steps):
            score, matches = self.compute_step_score(
                step_text, k0_keywords, k1_keywords, k2_keywords
            )
            step_scores.append({
                'step_idx': i + 1,
                'score': score,
                'matches': matches,
                'text': step_text[:150]  # 150
            })
            total_score += score
        
        # 
        order_bonus = self.compute_order_bonus(step_scores, k0_keywords, k1_keywords, k2_keywords)
        total_score += order_bonus
        
        # 
        coverage_penalty = self.compute_coverage_penalty(step_scores, k0_keywords, k1_keywords, k2_keywords)
        total_score += coverage_penalty
        
        # [0,1]
        max_possible_score = self.weight_k0 + self.weight_k1 + self.weight_k2 + 0.1  # +0.1bonus
        normalized_score = np.clip(total_score / max_possible_score, 0.0, 1.0)
        
        return normalized_score, step_scores, order_bonus, coverage_penalty
