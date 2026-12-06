import json,base64,subprocess,os,sys,urllib.request,urllib.error
env=dict(os.environ,CLOUDSDK_ACTIVE_CONFIG_NAME="evenprod")
tok=subprocess.check_output([os.path.expanduser("~/google-cloud-sdk/bin/gcloud"),"auth","print-access-token"],env=env,text=True,timeout=60).strip()
subprocess.run(["ffmpeg","-y","-loglevel","error","-f","lavfi","-i","sine=frequency=440:duration=3","-ar","16000","-ac","1","probe.wav"],check=True)
b=base64.b64encode(open("probe.wav","rb").read()).decode()
body={"contents":[{"role":"user","parts":[{"inlineData":{"mimeType":"audio/wav","data":b}},{"text":"Say OK and describe the audio in 5 words."}]}],"generationConfig":{"temperature":0,"maxOutputTokens":50}}
models=sys.argv[1].split(","); locs=sys.argv[2].split(",")
for loc in locs:
  for m in models:
    host="aiplatform.googleapis.com" if loc=="global" else f"{loc}-aiplatform.googleapis.com"
    url=f"https://{host}/v1/projects/even-prod/locations/{loc}/publishers/google/models/{m}:generateContent"
    req=urllib.request.Request(url,data=json.dumps(body).encode(),headers={"Authorization":"Bearer "+tok,"Content-Type":"application/json"})
    try:
        r=json.load(urllib.request.urlopen(req,timeout=90)); 
        print(loc,m,"OK",json.dumps(r.get("candidates",[{}])[0].get("content",{}))[:150],r.get("usageMetadata"))
    except urllib.error.HTTPError as e:
        print(loc,m,"HTTP",e.code,e.read().decode()[:200].replace("\n"," "))
    except Exception as e: print(loc,m,"ERR",repr(e)[:150])
