import boto3,json,time
s=boto3.Session(profile_name="bedrock",region_name="ap-south-1")
r=s.client("bedrock-runtime")
for mid,inf in [("global.anthropic.claude-sonnet-5-5",{"maxTokens":20}),("global.anthropic.claude-sonnet-5-5",{"maxTokens":20,"topP":1.0}),("global.anthropic.claude-sonnet-4-6",{"temperature":0,"maxTokens":20})]:
    try:
        t=time.time()
        o=r.converse(modelId=mid,messages=[{"role":"user","content":[{"text":"Reply with the single word OK."}]}],inferenceConfig=inf)
        print(mid,inf,"OK",o["output"]["message"]["content"][0]["text"][:30],o["usage"],"%.1fs"%(time.time()-t))
    except Exception as e: print(mid,inf,"ERR",type(e).__name__,str(e)[:160])
