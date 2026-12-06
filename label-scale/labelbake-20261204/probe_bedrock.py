import boto3,sys,time,json
from botocore.config import Config
fmt=sys.argv[1]
c=boto3.Session(profile_name="bedrock",region_name="ap-south-1").client("bedrock-runtime",config=Config(read_timeout=280,retries={"max_attempts":1}))
b=open(sys.argv[2]+"."+fmt,"rb").read()
t=time.time()
try:
    r=c.converse(modelId="mistral.voxtral-small-24b-2507",messages=[{"role":"user","content":[{"audio":{"format":fmt,"source":{"bytes":b}}},{"text":"Transcribe the first two sentences you hear."}]}],inferenceConfig={"temperature":0,"maxTokens":200})
    print(fmt,"OK",round(time.time()-t,1),r["usage"],r["output"]["message"]["content"][0]["text"][:300])
except Exception as e: print(fmt,"ERR",type(e).__name__,str(e)[:300])
