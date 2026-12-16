import requests
def analyze_with_gemini(api_key, report, model="gemini-2.5-flash"):
    if not api_key: raise RuntimeError("Configure a chave Gemini no painel.")
    url=f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
    prompt = (
      "Você é um analista de desempenho de futebol. Analise SOMENTE os dados fornecidos. "
      "Não invente passes, posse, distância, velocidade, identidade de atletas ou eventos não medidos. "
      "Diferencie observações, hipóteses e limitações. Produza em português: resumo executivo, "
      "pontos observáveis, perguntas para revisão humana, limitações e próximos dados necessários. "
      "Se os dados forem insuficientes, diga claramente. Dados: "
      + str(report)[:25000]
    )
    r=requests.post(url,params={"key":api_key},json={"contents":[{"parts":[{"text":prompt}]}],
        "generationConfig":{"temperature":0.2,"maxOutputTokens":1200}},timeout=60)
    if r.status_code>=400: raise RuntimeError(f"Gemini API ({r.status_code}): {r.text[:600]}")
    data=r.json()
    return data["candidates"][0]["content"]["parts"][0]["text"]
