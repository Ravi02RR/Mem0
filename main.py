from mem0 import Memory  # ====> a library for managing memory in applications 
from dotenv import load_dotenv
import os
from openai import OpenAI
load_dotenv()

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")


config = {  #===> configuration settings for the application
    "version": "v1.1",
    "embedder": {
        "provider": "openai",
        "config": {
            "model": "text-embedding-3-small",
            "api_key": OPENAI_API_KEY
        }
    },
   "llm": {
        "provider": "openai",
        "config": {
            "model": "gpt-4.1",
            "api_key": OPENAI_API_KEY
        }
    },
    "vector_store": {
        "provider": "qdrant",
        "config": {
            "host": "localhost",
            "port": 6333,
           
        }
    },
    "graph_store": {
        "provider": "neo4j",
        "config": {
            "url": "bolt://localhost:7687",
            "username": "neo4j",
            "password": "testpassword@12"
        }
    }
}


memory_client=Memory.from_config(config)
openAiClient=OpenAI(api_key=OPENAI_API_KEY)





def chat(message):
    memor_message=memory_client.search(message,user_id="user1")
    # print("Relevant Memory:",memor_message)

    relavemt_memory=""
    if memor_message and 'results' in memor_message:
        for mem in memor_message['results']:
            if isinstance(mem, dict) and 'memory' in mem and 'score' in mem:
                relavemt_memory += f"{str(mem['memory'])}: {str(mem['score'])}\n"
    elif isinstance(memor_message, list):
        for mem in memor_message:
            if hasattr(mem, 'memory') and hasattr(mem, 'score'):
                relavemt_memory += f"{str(mem.memory)}: {str(mem.score)}\n"


    message=[
        {"role": "system", "content": f"You are a helpful assistant. Use the following relevant pieces of context to answer the question at the end. If you don't know the answer, just say that you don't know, don't try to make up an answer. Relevant context: {relavemt_memory}"},
        {"role": "user", "content": message}
    ]
    openAiResponse=openAiClient.chat.completions.create(
        model="gpt-4.1",
        messages=message
    )
    message.append({"role": "assistant", "content": openAiResponse.choices[0].message.content})
    memory_client.add(message,user_id="user1")
    return openAiResponse.choices[0].message.content

while True:
    message=input("You: ")
    if message.lower() in ["exit", "quit"]:
        break
    response=chat(message)
    print("Bot:", response)
