from elysia import configure
configure(
    base_model="cpatonn/Qwen3-4B-Instruct-2507-AWQ-4bit",
    base_provider="openai",
    complex_model="cpatonn/Qwen3-4B-Instruct-2507-AWQ-4bit", 
    complex_provider="openai",
    model_api_base="http://localhost:5557/v1",
    openai_api_key="sk-dummy",
    weaviate_is_local=True,
    wcd_url="http://localhost:12345",  # or "localhost"
    local_weaviate_port=12345,
    local_weaviate_grpc_port=50051,
)


import requests, json
url = "https://raw.githubusercontent.com/weaviate/weaviate-examples/main/jeopardy_small_dataset/jeopardy_tiny.json"
resp = requests.get(url)
data = json.loads(resp.text)
print(data)
"""data: [{'Category': 'SCIENCE', 'Question': 'This organ removes excess glucose from the blood & stores it as glycogen', 'Answer': 'Liver'}, {'Category': 'ANIMALS', 'Question': "It's the only living mammal in the order Proboseidea", 'Answer': 'Elephant'}, {'Category': 'ANIMALS', 'Question': 'The gavial looks very much like a crocodile except for this bodily feature', 'Answer': 'the nose or snout'}, {'Category': 'ANIMALS', 'Question': 'Weighing around a ton, the eland is the largest species of this animal in Africa', 'Answer': 'Antelope'}, {'Category': 'ANIMALS', 'Question': 'Heaviest of all poisonous snakes is this North American rattlesnake', 'Answer': 'the diamondback rattler'}, {'Category': 'SCIENCE', 'Question': "2000 news: the Gunnison sage grouse isn't just another northern sage grouse, but a new one of this classification", 'Answer': 'species'}, {'Category': 'SCIENCE', 'Question': 'A metal that is "ductile" can be pulled into this while cold & under pressure', 'Answer': 'wire'}, {'Category': 'SCIENCE', 'Question': 'In 1953 Watson & Crick built a model of the molecular structure of this, the gene-carrying substance', 'Answer': 'DNA'}, {'Category': 'SCIENCE', 'Question': 'Changes in the tropospheric layer of this are what gives us weather', 'Answer': 'the atmosphere'}, {'Category': 'SCIENCE', 'Question': 'In 70-degree air, a plane traveling at about 1,130 feet per second breaks it', 'Answer': 'Sound barrier'}]"""
# print(data)
# from elysia.util.client import ClientManager

# client_manager = ClientManager()

# with client_manager.connect_to_client() as client:

#     if client.collections.exists("JeopardyQuestion"):
#         client.collections.delete("JeopardyQuestion")

#     client.collections.create(
#         "JeopardyQuestion"
#     )

#     jeopardy = client.collections.get("JeopardyQuestion")
#     response = jeopardy.data.insert_many(data)

#     if response.has_errors:
#         print(response.errors)
#     else:
#         print("Insert complete.")


# from elysia import preprocess
# preprocess("JeopardyQuestion")

from elysia import Tree
tree = Tree()
response, objects = tree(
    "Find a single question about Science",
    collection_names = ["JeopardyQuestion"]
)