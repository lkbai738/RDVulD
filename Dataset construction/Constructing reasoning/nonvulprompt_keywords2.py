from string import Template

PROMPT_SAFE_LINE = Template("""
You are a professional C/C++ code security analyst. Your task is to analyze a function that has been confirmed to contain **no security vulnerability** and identify the key implementation details that reflect its security properties.

## Background
This is a safe function from a real open-source project and has passed security review. We need to extract the key code that demonstrates **secure programming practices** so that it can be used to build a feature set for safe code.

## Function to analyze
```c
$func_before
```
## Auxiliary information
The following is the processed reasoning explanation for the function. Use it only as a reference, and combine it with the analysis task before producing the output.
answers_cot:$answers_cot
## Analysis task
Identify and extract key code lines that reflect the following security properties, including but not limited to:

### Priority 1: Input validation and boundary checks
- NULL pointer checks
- Parameter validity checks
- Array boundary checks
- Integer overflow checks

### Priority 2: Resource management
- Paired memory allocation and release
- Correct closing of file descriptors or handles
- Resource cleanup on error paths

### Priority 3: Error handling
- Return-value checks for critical operations
- Logic for handling exceptional cases
- Error propagation mechanisms

### Priority 4: Secure API usage
- Use safer function variants, such as `strncpy` instead of `strcpy`
- Explicitly specify buffer sizes
- Avoid dangerous operations, such as unchecked pointer dereferences

## Output requirements
Return the output in JSON format with two fields:

1. critical_lines: an array of strings, where each element is a complete code line
   - Select 4-6 code lines that best reflect the function's security properties.
   - Each line must be a complete line from the original function, preserving the original formatting.
   - Sort the lines by their order of appearance in the function.

2. security_keywords: an array of strings containing the extracted security-related key elements
   - Include variable names, function names, and macro definitions.
   - Prioritize identifiers related to security checks.
   - Examples: NULL, malloc, free, strlen, return, error, etc.

## Output example
{
  "k0": {
    "critical_lines": [
      "if (buffer == NULL || size <= 0) {",
      "char *temp = malloc(size);",
      "if (temp == NULL) {",
      "memcpy(temp, buffer, size);",
      "free(temp);"
    ],
    "security_keywords": ["buffer", "NULL", "size", "malloc", "free", "memcpy", "temp"]
  }
}

## Important notes
- Output only JSON. Do not include any explanatory text.
- Do not use Markdown code fences.
- `critical_lines` must be an array of strings.
- Keywords should be single identifiers. Do not include operators or syntax symbols.
- If the function code is unclear, analyze it as best as possible and add an `uncertainty` field.
""")
