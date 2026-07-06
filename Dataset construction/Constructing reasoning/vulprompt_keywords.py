from string import Template

PROMPT_VUL_LINE = Template("""
You are a professional code security analyst specializing in C/C++ vulnerabilities.
Compare the pre-fix and post-fix code, identify the vulnerable line in the original version,
and extract key variables and function names from that line as keywords.

Task:
1. Analyze the provided func_before (vulnerable version) and func_after (fixed version).
2. Identify the key difference between the two versions.
3. Determine the exact vulnerable line in func_before.
4. Extract the main keywords from that line.

Input:
func_before:
$func_before

func_after:
$func_after

lines_before: $lines_before
lines_after: $lines_after

Return only a JSON-style dictionary in plain text with the following structure:
{
  "k0": {
    "code": "vulnerable code line",
    "keywords": ["keyword1", "keyword2", "..."]
  }
}

Important:
- Do not output any explanatory text.
- Do not wrap the output in markdown code fences.
""")
