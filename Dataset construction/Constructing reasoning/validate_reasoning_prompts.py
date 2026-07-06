from string import Template

PROMPT1 = Template(
"""
You are a security reasoning verifier. Given the function code and an existing Chain-of-Thought reasoning result, perform semantic consistency verification.

Function:
$func

Generated reasoning:
$answer_cot

Please verify the reasoning step-by-step and answer the following:
1. Does each reasoning step correspond to a concrete code statement or expression in the function?
2. Is the reasoning logic consistent with the actual function semantics?
3. Point out any step that is unsupported, inconsistent, or unrelated to the function.

Respond with a concise verification summary using the following format:
- Semantic consistency: [valid/invalid]
- Inconsistency reasons: ...
""")

PROMPT2 = Template(
"""
Now perform security semantic matching.

Target label: $target
Description: $summary
CWE ID: $cwe_id

Generated reasoning:
$answer_cot

If target = 1 (vulnerable):
- Check whether the reasoning explicitly identifies the key code pattern that triggers the vulnerability.
- Verify whether the reasoning is aligned with the CWE semantics.
- Do not change the original vulnerability label.

If target = 0 (safe):
- Confirm that the reasoning provides a reasonable safety analysis.
- Ensure it does not claim a vulnerability without evidence.

Provide the result in this format:
- Security matching: [valid/invalid]
- Validation reasons: ...
""")

PROMPT3 = Template(
"""
Perform the final validation decision.
Based on the previous semantic consistency check and security semantic matching, decide whether the reasoning annotation is acceptable.
Do not modify the original target label.

Final decision format:
- Final decision: [VALID/INVALID]
- Reason: ...
""")
