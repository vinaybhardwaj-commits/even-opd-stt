import jl
tx,a,b=jl.converse("global.anthropic.claude-sonnet-5-5",[{"text":"Reply with JSON {\"ok\":true}"}]); print("sonnet",a,b,tx[:100])
