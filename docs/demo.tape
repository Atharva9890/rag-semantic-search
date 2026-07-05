Output docs/demo.gif
Set Shell "zsh"
Set FontSize 18
Set Width 1200
Set Height 700
Set Theme "Dracula"
Set TypingSpeed 40ms
Set Padding 20

Type "source .venv/bin/activate"
Enter
Sleep 500ms

Type "python -m app.ingest docs/sample_docs"
Enter
Sleep 2500ms

Type "python -m eval.evaluate 3"
Enter
Sleep 2500ms

Type 'python -c "from app.rag import answer; r = answer(\"What happens when a Kafka partition leader crashes?\"); print(r.answer)"'
Enter
Sleep 14s
