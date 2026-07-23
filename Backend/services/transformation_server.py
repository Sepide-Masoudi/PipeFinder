import ast
import io
import json
import os

import pandas as pd
import yaml
from flask import Flask, request

from Backend.services.transformations import aggregation
from Backend.services.transformations import filters
from Backend.services.transformations import misc

app = Flask(__name__)
port = int(os.environ.get('PORT', 5200))


@app.route('/catalog', methods=['GET'])
def getCatalog():
    content = json.loads(request.data)

    try:
        with open("../data/Catalogs/transformation_catalog.yml") as stream:
            catalog = yaml.safe_load(stream)
    except FileNotFoundError:
        return {"text":"could not find the main catalog"}
    try:
        return catalog[content['function_name']]
    except KeyError:
        return {"text":"no such function found"}

@app.route('/sum', methods=['PUT'])
def call_sum():

    content = json.loads(request.data)

    df = pd.read_json(io.StringIO(content['data']))
    df = aggregation.getSum(df, content['args'])

    try:
        data = df.to_json()
    except AttributeError:
        data = pd.Series(df).to_json()

    return {'data':data}

@app.route('/max', methods=['PUT'])
def call_max():
    content = json.loads(request.data)

    try:
        df = pd.read_json(io.StringIO(content['data']))
    except ValueError:
        df = pd.Series(ast.literal_eval(content['data']))
    df = filters.getMax(df, content['args'])

    if isinstance(df,pd.Series) or isinstance(df,pd.DataFrame):
        return {'data': df.to_json()}
    else:
        return {'data': json.dumps(df)}
@app.route('/divide', methods=['PUT'])
def call_divide():
    content = json.loads(request.data)

    try:
        df = pd.read_json(io.StringIO(content['data']))
    except ValueError:
        df = pd.Series(ast.literal_eval(content['data']))
    df = aggregation.divide(df, content['args'])

    if isinstance(df,pd.Series) or isinstance(df,pd.DataFrame):
        return {'data': df.to_json()}
    else:
        return {'data': json.dumps(df)}

@app.route('/min', methods=['PUT'])
def call_min():
    content = json.loads(request.data)

    try:
        df = pd.read_json(io.StringIO(content['data']))
    except ValueError:
        df = pd.Series(ast.literal_eval(content['data']))
    df = filters.getMin(df, content['args'])

    if isinstance(df,pd.Series) or isinstance(df,pd.DataFrame):
        return {'data': df.to_json()}
    else:
        return {'data': json.dumps(df)}

@app.route('/combine', methods=['PUT'])
def call_combine():
    content = json.loads(request.data)

    try:
        df1 = pd.read_json(io.StringIO(content['data_1']))
    except ValueError:
        df1 = pd.Series(ast.literal_eval(content['data_1']))

    try:
        df2 = pd.read_json(io.StringIO(content['data_2']))
    except ValueError:
        df2 = pd.Series(ast.literal_eval(content['data_2']))

    df = aggregation.combineProducts(df1,df2,content["data_1_name"],content["data_2_name"], content['args'])

    return {'data': df.to_json()}

@app.route('/mean', methods=['PUT'])
def call_mean():
    content = json.loads(request.data)

    df = pd.read_json(io.StringIO(content['data']))
    df = aggregation.mean(df, content['args'])

    try:
        data = df.to_json()
    except AttributeError:
        data = pd.Series(df).to_json()
    return {'data': data}

@app.route('/filter', methods=['PUT'])
def call_filter():
    content = json.loads(request.data)

    df = pd.read_json(io.StringIO(content['data']))
    df = filters.applyFilter(df, content['args'])

    return {'data': df.to_json()}

@app.route('/sortby', methods=['PUT'])
def call_sortby():
    content = json.loads(request.data)

    try:
        df = pd.read_json(io.StringIO(content['data']))
    except ValueError:
        df = pd.Series(ast.literal_eval(content['data']))
    df = misc.sortby(df, content['args'])

    return {'data': df.to_json()}

@app.route('/retrieve', methods=['PUT'])
def call_retrieve():
    url = func_dict["product"]
    response = requests.get(url)
    content = json.loads(response.text)

    try:
        df = pd.read_json(io.StringIO(content['data']))
    except ValueError:
        df = pd.Series(ast.literal_eval(content['data']))

    return {'data': df.to_json()}

@app.route('/count', methods=['PUT'])
def call_count():
    content = json.loads(request.data)

    df = pd.read_json(io.StringIO(content['data']))
    df = aggregation.count(df, content['args'])

    try:
        data = df.to_json()
    except AttributeError:
        data = pd.Series(df).to_json()

    return {'data': data}

@app.route('/returnResult', methods=['PUT'])
def call_return():
    content = json.loads(request.data)

    return {'data': content}

if __name__ == "__main__":
    app.run(debug=True, host="0.0.0.0", port=port)