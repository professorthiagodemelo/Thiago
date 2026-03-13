import os
from tavily import TavilyClient
import anthropic
import json

tavily = TavilyClient(api_key=os.environ["TAVILY_API_KEY"])
claude = anthropic.Anthropic()


def pesquisar(query):
    return tavily.search(query=query, search_depth="advanced", max_results=5)


def agente_pesquisador(tema_principal, max_rodadas=5):
    historico = []
    dados_coletados = []

    prompt_inicial = f"""
    Você é um agente de pesquisa profunda. Seu objetivo é pesquisar exaustivamente sobre:
    {tema_principal}

    A cada rodada você deve:
    1. Decidir qual busca fazer a seguir
    2. Analisar o que encontrou
    3. Identificar lacunas no conhecimento
    4. Decidir se precisa de mais pesquisa ou já tem o suficiente

    Responda sempre em JSON:
    {{
        "proxima_busca": "query para buscar ou null se terminou",
        "insights": "o que descobriu nessa rodada",
        "lacunas": "o que ainda precisa descobrir",
        "continuar": true/false
    }}
    """

    historico.append({"role": "user", "content": prompt_inicial})

    for rodada in range(max_rodadas):
        print(f"\n--- Rodada {rodada + 1} ---")

        # Claude decide o que buscar
        resposta = claude.messages.create(
            model="claude-sonnet-4-6",
            max_tokens=1000,
            messages=historico,
        )

        decisao = json.loads(resposta.content[0].text)
        print(f"Buscando: {decisao['proxima_busca']}")

        if not decisao["continuar"] or not decisao["proxima_busca"]:
            print("Pesquisa concluída.")
            break

        # Executa a busca
        resultados = pesquisar(decisao["proxima_busca"])
        dados_coletados.append(
            {
                "query": decisao["proxima_busca"],
                "resultados": resultados,
                "insights": decisao["insights"],
            }
        )

        # Atualiza o histórico
        historico.append({"role": "assistant", "content": resposta.content[0].text})
        historico.append(
            {
                "role": "user",
                "content": f"Resultados da busca: {json.dumps(resultados, ensure_ascii=False)}",
            }
        )

    # Síntese final
    sintese = claude.messages.create(
        model="claude-sonnet-4-6",
        max_tokens=4000,
        messages=[
            {
                "role": "user",
                "content": f"""
            Com base em toda a pesquisa realizada abaixo, produza um relatório
            técnico completo e estruturado em português brasileiro:

            {json.dumps(dados_coletados, ensure_ascii=False)}
            """,
            }
        ],
    )

    return sintese.content[0].text


if __name__ == "__main__":
    resultado = agente_pesquisador(
        "Planejamento urbano de longo prazo para Caxias do Sul RS Brasil - "
        "dados de infraestrutura, segurança, cultura e comparativos internacionais"
    )
    print(resultado)
