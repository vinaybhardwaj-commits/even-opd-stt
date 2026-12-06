import jl,json,time
mp3=jl.clip_mp3("tmp/bfkh1rebsk23aubd2tiul591bg.flac",60,15)
print("mp3 bytes",len(mp3))
P="Listen to this clip from a hospital consultation in India (English/Kannada/Hindi/Telugu mixed). List every drug, test/procedure and diagnosis name you actually hear, in English as spoken. Return ONLY JSON: {\"heard\":[{\"word\":str,\"type\":\"drug|test|dx\"}]}"
for m in ("gemini-4-hydrogen","gemini-4-neon"):
    try:
        t0=time.time(); tx,a,b=jl.gemini(m,mp3,P); print(m,round(time.time()-t0,1),a,b,tx[:200].replace("\n"," "))
    except Exception as e: print(m,"ERR",e)
try:
    tx,a,b=jl.converse("mistral.voxtral-small-24b-2507",[{"audio":{"format":"mp3","source":{"bytes":mp3}}},{"text":P}]); print("voxtral",a,b,tx[:200])
except Exception as e: print("voxtral ERR",e)
try:
    tx,a,b=jl.converse("global.anthropic.claude-sonnet-5-5",[{"text":"Reply with JSON {\"ok\":true}"}]); print("sonnet",a,b,tx[:100])
except Exception as e: print("sonnet ERR",e)
gw=jl.gateway()
try:
    r=gw.call("POST","/v1/chat/completions",{"model":"sarvam-105b","messages":[{"role":"user","content":"Return JSON {\"ok\":true}"}],"max_tokens":1500}); print("105b",json.dumps(r,ensure_ascii=False)[:500])
except Exception as e: print("105b ERR",e)
try:
    r=gw.call("POST","/translate",{"input":"ನಾನು ಮಾತ್ರೆ ತಗೊಂಡೆ","source_language_code":"kn-IN","target_language_code":"en-IN","model":"sarvam-translate:v1"}); print("tr",r)
except Exception as e: print("tr ERR",e)
try:
    r=gw.call("POST","/transliterate",{"input":"ಪ್ಯಾಂಟೊಪ್ರಜೋಲ್ ಮಾತ್ರೆ","source_language_code":"kn-IN","target_language_code":"en-IN"}); print("tl",r)
except Exception as e: print("tl ERR",e)
