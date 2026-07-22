# 5-Day Execution Plan

## Day 1 — Make it run
- copy `.env.example` to `.env`
- add model API key
- start app locally
- upload one ADaM XPT file
- verify dataset inspector works
- add 3 to 5 key knowledge documents
- build knowledge index

## Day 2 — Make it useful
- test 20 real biometrics / CDISC questions
- refine `prompts/system_prompt.md`
- add your terminology and naming conventions
- test SAP, TLF, and reviewer-facing prompts

## Day 3 — Make it deployable
- provision Linux VM
- install Docker and Docker Compose
- copy project to server
- run `docker compose up --build -d`
- verify access from browser

## Day 4 — Make it trustworthy
- run validation checklist
- document known limitations
- test with one SDTM and one ADaM dataset
- verify grounded answering from your documents

## Day 5 — Make it live
- change default credentials
- back up `.env` and `data/knowledge/`
- onboard a few users
- collect feedback
- freeze prompt version 1.0
