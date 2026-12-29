from assistant.llm import chat

response = chat([
    {
        "role": "system",
        "content": "Answer briefly."
    },
    {
        "role": "user",
        "content": "What is Retrieval Augmented Generation?"
    }
])

print(response)