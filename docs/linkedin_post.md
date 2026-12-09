# LinkedIn post (draft)

Replace `[LIVE LINK]` after deploying and attach the demo video before posting.

---

My AI study assistant decided that "What are grana?" was less related to my biology notes than "Who won the 2018 World Cup?"

Fixing what that taught me took answer accuracy from 88% to 96%.

I built an app where you upload a PDF, your notes or a YouTube lecture, and it answers only from that material, citing the page or timestamp, plus summaries, flashcards and quizzes. No LangChain, no LlamaIndex: chunking, retrieval, structured output, evals and cost tracking are all hand-written on the plain OpenAI API.

The lesson: a similarity threshold is a cost filter, not a relevance filter.

To save money, the app skipped the LLM whenever the best match scored below 0.3. But "What are grana?" (three words, one rare term) matched its correct page at 0.067, while the World Cup question scored 0.124. No threshold can separate those two. So I lowered it to 0.05 and let the grounding prompt do the refusing: false refusals went from 1 to 0, and it still refused all 4 questions the notes can't answer.

Measured on 28 hand-written questions, graded by a different model so nothing grades itself: 96% accuracy, 4/4 correct refusals, $0.00048 per question. The whole build cost about $0.05 of API credit.

Demo: [LIVE LINK]
Code: https://github.com/mrfurqan295/ai-study-assistant

What's the most surprising thing your evals have caught?

#AIEngineering #RAG #LLM #BuildInPublic #Python

---

## Alternative hook (a different lesson)

My retriever could never find one fact in my notes, and nothing raised an error. The embedding model reads only 256 tokens and silently drops the rest, so with 500-token chunks a sentence at the end of a page was in no vector at all. 220-token chunks fixed it and used 42% fewer tokens per question.
