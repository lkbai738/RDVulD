from string import Template

FEW_SHOT_EXAMPLES = """
Example 1:
Code:
void copy(char *input) {
char buf[10];
strcpy(buf, input);
}
cot:
Step 1: The `strcpy` function is used in the code;
Step 2: `strcpy` does not perform boundary checking;
Step 3: `buf` length is fixed to 10 bytes;
Step 4: If the length of `input` exceeds 10 bytes, it may cause buffer overflow.
Conclusion: The code has a stack overflow risk, so there is a vulnerability.
Example 2:
Code:
void safe_copy(char *input) {
char buf[10];
strncpy(buf, input, 9);
buf[9] = '\\0';
}
cot:
Step 1: `buf` is a 10-byte buffer;
Step 2: Use `strncpy` to limit the copy length to no more than 9 bytes;
Step 3: Manually set the terminator to ensure the string ends safely;
Step 4: There is no cross-bounds access during the whole process.
Conclusion: The code is well designed, has no vulnerabilities.
"""

PROMPT1 = Template(
"""
prompt1:
You are a code security expert specializing in vulnerability analysis of C/C++ code.
Your task is to parse func according to its target. Target is a vulnerability flag.
target = 1 means the function contains a vulnerability. target = 0 means the function is safe.
Please analyze the following function step by step in Chain-of-Thought style and produce `answer_cot`.
function: $func
target: $target
Please begin the reasoning (answer_cot) in the format:
Step 1: ...
Step 2: ...
...
Conclusion: the code is [safe/vulnerable].
Important: Please generate the answer_cot strictly as plain text. Do NOT use Markdown formatting such as **bold**, bullet points, or horizontal rules. Only use a numbered step-by-step format followed by a plain conclusion like "the code is safe" or "the code is vulnerable".
Warning: Your entire reasoning process is based on functions, and you cannot guess at situations or assumptions outside of functions.
""")
PROMPT2 = Template(
"""
Here are two example reasoning processes (few-shot) for similar functions.
Please revise and improve your previous answer_cot by strictly following their structure.
Requirements:
- Your reasoning must follow the step-by-step Chain-of-Thought format used in the examples.
- Start directly with the analysis of the function (no introductory sentences).
- Keep the reasoning clear, direct, and logically sound.
- The answer_cot must end with: “the code is safe” or “the code is vulnerable”.
$FEW_SHOT_EXAMPLES
""")
PROMPT3 = Template(
"""
Now here is the vulnerability description and CWE ID for the function you analyzed:

- Description: $description
- CWE ID: $cwe_id
Please review your previous answer_cot.Based on the description content and CWE ID type,
if any step is logically inconsistent or misses important insights, revise accordingly.
You must keep the Chain-of-Thought format and avoid changing the structure.
(Note that the description may not be accurate, so it is for reference only.
If you think it is incorrect, you can ignore this description.)
""")
PROMPT4 = Template(
"""
Please now finalize your answer_cot.
Carefully check whether it:
- Follows the Chain-of-Thought (CoT) format (Step 1, Step 2, …)
- Clearly and logically explains whether the function is vulnerable
- The answer_cot must start with step1 .
- The conclusion must match the given target.
Finally, you need to carefully check if the answers in answer_cot are redundant. If there are any unnecessary explanations, you can delete them.
If your previous answer_cot already meets these requirements, you may return it unchanged. Otherwise, please revise and improve it.
""")
