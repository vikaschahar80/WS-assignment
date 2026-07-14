

# How many prior conversation turns are included as context in LLM prompts.
MAX_HISTORY_TURNS_IN_PROMPT = 5

# How many times complete_structured() retries after malformed JSON output
# from the LLM, before giving up and raising.
DEFAULT_JSON_PARSE_RETRIES = 1

# Judge score bounds (inclusive), enforced via Pydantic Field(ge=..., le=...)
# in JudgeResult but referenced here so both the schema and any UI/validation
# code share the same bounds.
JUDGE_SCORE_MIN = 0
JUDGE_SCORE_MAX = 10
