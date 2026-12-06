import boto3,json
s=boto3.Session(profile_name="bedrock",region_name="ap-south-1")
b=s.client("bedrock")
try:
    for m in b.list_foundation_models(byProvider="Anthropic")["modelSummaries"]:
        print("FM",m["modelId"],m.get("modelLifecycle",{}).get("status"),m.get("inferenceTypesSupported"))
except Exception as e: print("FM err",type(e).__name__,str(e)[:200])
try:
    for p in b.list_inference_profiles(maxResults=200)["inferenceProfileSummaries"]:
        if "anthropic" in p["inferenceProfileId"]: print("IP",p["inferenceProfileId"],p["status"],p.get("type"))
except Exception as e: print("IP err",type(e).__name__,str(e)[:200])
