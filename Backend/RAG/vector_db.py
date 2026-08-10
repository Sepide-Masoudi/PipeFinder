import uuid
from typing import List

import yaml
from dotenv import load_dotenv
from langchain_core.documents import Document

from Backend import models

load_dotenv()


def _add_transformation(functionName: str, description: dict, enriched: bool = True):
    vector_store = models.getVectorStore()

    if enriched:
        text = f"function name:{functionName}\n"
        for k, v in description.items():
            text += f"{k}: {v}\n"
    else:
        text = f"function name:{functionName}\n"
        if "base_api" in description:
            text += f"base_api: {description['base_api']}\n"
        _params = []
        for _p in description.get("filter_dict", []):
            if isinstance(_p, dict):
                _params.extend(_p.keys())
        if _params:
            text += "parameters: " + ", ".join(_params) + "\n"

    doc = [Document(page_content=text, metadata={"type": "function", "id": str(uuid.uuid4()),"name":functionName})]
    vector_store.add_documents(doc)

def add_transformations(functionName: str | None, enriched: bool = True):
    try:
        with open("../data/Catalogs/transformation_catalog.yml") as stream:
            data = yaml.safe_load(stream)
            if functionName is not None:
                _add_transformation(functionName, data[functionName], enriched)
                return
    except FileNotFoundError:
        print("Could not find the file catalog at data/Catalogs/ . Wont proceed")
        return
    except KeyError:
        print("Could not find the specified function in the catalog. Wont proceed")
        return

    for k, v in data.items():
        _add_transformation(k, v, enriched)


def _add_product(productName: str, description:dict, collection, enriched: bool = True):
    vector_store = models.getVectorStore()

    meta_dict = {"name": productName,
                "type": "products",
                 "collection":collection,
                 "id": str(uuid.uuid4())}

    if enriched:
        page_content = description["description"]
    else:
        _cols = []
        for _c in description.get("columns", []):
            if isinstance(_c, dict):
                _cols.extend(_c.keys())
            else:
                _cols.append(str(_c))
        page_content = productName + ": " + ", ".join(_cols)

    doc = Document(page_content=page_content, metadata=meta_dict)

    vector_store.add_documents([doc])


def add_products(collection, productName: str | None, enriched: bool = True):
    try:
        with open(f"../data/Catalogs/{collection}.yml") as stream:
            data = yaml.safe_load(stream)
        if productName is not None:
            _add_product(productName, data[productName], collection, enriched)
            return
    except FileNotFoundError:
        print(f"Could not find the product describtions at /data/{collection}/. Wont proceed")
        return
    except KeyError:
        print("Could not find the specified product in the catalog. Wont proceed")
        return

    for k, v in data.items():
        _add_product(k, v, collection, enriched)

def _add_collection(collection_name, description):
    vector_store = models.getVectorStore("collection_level")

    meta_dict = {"name": collection_name,
                 "id": str(uuid.uuid4())}

    doc = Document(page_content=description, metadata=meta_dict)
    vector_store.add_documents([doc])


def add_collections(collection_name=None):
    try:
        with open("../data/Catalogs/catalog.yml") as stream:
            catalog = yaml.safe_load(stream)
            if collection_name is not None:
                _add_collection(catalog[collection_name]["name"], catalog[collection_name]["description"])
    except FileNotFoundError:
        print("could not find the main catalog")
        return
    except KeyError:
        print("Could not find the collection. Wont proceed")
        return

    for k, v in catalog.items():
        _add_collection(catalog[k]["name"], catalog[k]["description"])

def delete(entry_id: List | None, collection=None):
    vector_store = models.getVectorStore(collection)

    if entry_id is None:
        vector_store.delete_collection()
    else:
        vector_store.delete(entry_id)

if __name__ == "__main__":
    pass