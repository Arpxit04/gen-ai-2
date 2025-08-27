from langchain_huggingface import HuggingFaceEndpoint, ChatHuggingFace
from dotenv import load_dotenv
load_dotenv()

llm = HuggingFaceEndpoint(
    repo_id="mistralai/Mistral-7B-Instruct-v0.3"
)

model = ChatHuggingFace(llm=llm)

result = model.invoke("Give me a 5 line poem on cricket")

print(result.content)
