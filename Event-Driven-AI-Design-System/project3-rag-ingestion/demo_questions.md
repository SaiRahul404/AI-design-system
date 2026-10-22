# Demo questions

One question per sample document, with the answer it should find. Ask one **while** ingestion
is running: before its document is *Ready to search* you get "I don't have that in the documents
yet."; a few seconds later the same question is answered.

| Document | Question | Expected answer |
|---|---|---|
| Refund policy | How many days do customers have to return a product for a refund? | 45 days from delivery |
| Travel expenses | What is the hotel limit per night in London? | 220 euros |
| Remote work | What are the core hours? | 10:00 to 15:00 local time |
| Passwords and security | How long must a password be? | At least 14 characters |
| Onboarding | When does company orientation take place? | Mondays at 09:30 |
| Public holidays | How many floating holidays do we get? | Two per year |
| Parental leave | How many weeks of leave does the secondary caregiver get? | 10 weeks, fully paid |
| Equipment requests | How often are laptops replaced? | Every three years |
| Expense approvals | Who approves an expense of 3,000 euros? | The head of the department |
| Code of conduct | What is the gift limit from suppliers? | Below 75 euros |
| Incident response | How fast must on-call respond to a severity 1 page? | Within 15 minutes |
| Data retention | How long are server logs kept? | 90 days |
| Customer support hours | When is support open on Saturday? | 10:00 to 16:00 CET |
| Shipping times | What is the cut-off time for next-day express delivery? | 14:00 on a working day |
| Product warranty | How long is the warranty on the Evergreen line? | Five years |
| Training budget | How much is the yearly training budget? | 1,200 euros per person |
| Performance reviews | What is the highest rating on the review scale? | Oak |
| Office access | How much does a replacement badge cost? | 15 euros (first one free) |
| Sustainability | When must employees take the train instead of flying? | Trips under 500 km |
| Wellness allowance | How many free therapy sessions do employees get? | Six per year, through Clearwater |

**Not in any document** (should always get "I don't have that in the documents yet."):
- What is the CEO's favourite colour?

**The broken file:** `broken-scan.txt` is not readable text. It shows "Couldn't process this file"
and lands in the dead-letter queue at the reading step, while the other 20 carry on.
