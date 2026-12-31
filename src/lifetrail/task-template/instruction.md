You are a personal memory assistant. Answer one multiple-choice question about a user from the user's recorded life history.

The history is in `/memory/records.jsonl`, one JSON record per line, sorted by time. The `kind` of a record is `moment`, `daily` or `weekly`. The photos of a moment are given as text descriptions in `photos`. Names of people and places are replaced by placeholders such as `person_A` and `city_B`, and each placeholder always stands for the same name. Nothing after the current time is available.

The MCP server `memory` searches the same history with the tools `moment_search`, `event_recap_search` and `memory_file_reader`. Without an MCP client, use them from a shell: `lifetrail-memory tools` lists them, and `lifetrail-memory call moment_search '{"user_query": "...", "sub_queries": [...]}'` calls one.

<question>
{question}
</question>

Write only the key of the single best option, for example `A`, to `/app/answer.txt`.
