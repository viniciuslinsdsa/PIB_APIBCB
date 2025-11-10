# ================================================
# PIB BRASIL PRO v2.5
# Autor: Vinícius Arruda + Claude (Anthropic)
# Data: 10/11/2025
# ================================================

import pandas as pd
import numpy as np
from bcb import sgs
from datetime import datetime
import os
import time
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages

# ====================== CORES & ESTILO ======================
class Cores:
    VERDE = '\033[92m'; AMARELO = '\033[93m'; AZUL = '\033[94m'; ROXO = '\033[95m'
    CIANO = '\033[96m'; VERMELHO = '\033[91m'; NEGRITO = '\033[1m'; FIM = '\033[0m'
    BARRA = "█"; ORIGINAL = VERDE + "●" + FIM; CALCULADA = CIANO + "■" + FIM

def limpar_tela(): os.system('cls' if os.name == 'nt' else 'clear')

def titulo(texto):
    limpar_tela()
    print(f"{Cores.ROXO}{Cores.NEGRITO}")
    print("╔" + "═" * 76 + "╗")
    print(f"║{texto:^76}║")
    print("╚" + "═" * 76 + "╝")
    print(f"{Cores.FIM}")

def animacao(msg, t=1.5):
    print(f"{Cores.AZUL}{msg}", end="")
    for _ in range(3):
        for c in ["   ", "...", " ..", ".  "]:
            print(f"\r{Cores.AZUL}{msg}{c}{Cores.FIM}", end="", flush=True)
            time.sleep(0.15)
    print(f"\r{' ' * 90}\r", end="")

# ====================== DOWNLOAD ======================
def baixar_dados_bcb(data_inicio, data_fim, codigos):
    titulo("PIB BRASIL PRO v2.5.6 — Conectando ao Banco Central")
    print(f"{Cores.CIANO}Período: {data_inicio[:4]} → {data_fim} (hoje){Cores.FIM}\n")
    dados, erros = {}, []
    total = len(codigos)
    print(f"{Cores.VERDE}Baixando {total} séries oficiais do SGS...{Cores.FIM}\n")
    for i, (nome, codigo) in enumerate(codigos.items(), 1):
        progresso = Cores.BARRA * int(48 * i / total)
        print(f"{Cores.AZUL}[{progresso:<48}] {i:2d}/{total}{Cores.FIM} → {Cores.NEGRITO}{nome}{Cores.FIM}")
        try:
            serie = sgs.get({nome: codigo}, start=data_inicio, end=data_fim)
            if not serie.empty:
                dados[nome] = serie[nome]
                print(f"{Cores.VERDE}   OK → {len(serie)} obs.{Cores.FIM}")
            else:
                erros.append(nome)
                print(f"{Cores.VERMELHO}   Vazio{Cores.FIM}")
        except Exception as e:
            erros.append(f"{nome}: {e}")
            print(f"{Cores.VERMELHO}   ERRO: {e}{Cores.FIM}")
        time.sleep(0.2)
    if not dados:
        print(f"\n{Cores.VERMELHO}FALHA TOTAL{Cores.FIM}")
        return None
    df = pd.DataFrame(dados)
    print(f"\n{Cores.VERDE}{Cores.NEGRITO}Download concluído: {len(df.columns)} séries!{Cores.FIM}")
    animacao("Tratando dados...", 2)
    return df

# ====================== TRATAMENTO FINAL ======================
def tratar_dados(df_bcb):
    print(f"\n{Cores.ROXO}Etapa 2: Tratamento profissional dos dados{Cores.FIM}")
    
    df_bcb = df_bcb.reset_index().rename(columns={'Date': 'data'})
    df_bcb['data'] = pd.to_datetime(df_bcb['data'])
    df_bcb = df_bcb.sort_values('data').set_index('data')

    # Forçar numérico
    for col in df_bcb.columns:
        df_bcb[col] = pd.to_numeric(df_bcb[col], errors='coerce')

    # IPCA composto
    if 'ipca' in df_bcb.columns:
        df_bcb['ipca_fator'] = 1 + df_bcb['ipca'] / 100

    # SELIC - apenas meta e média
    if 'selic_meta' in df_bcb.columns:
        selic = df_bcb['selic_meta'].ffill()
        selic_last = selic.resample('Q').last()
        selic_media = selic.resample('Q').mean()
    else:
        selic_last = selic_media = pd.Series(dtype=float)

    # Agregação trimestral
    agg = {
        'ibc_br': 'mean', 'vendas_varejo': 'sum', 'balanca_comercial': 'sum',
        'arrecadacao_federal': 'sum', 'resultado_primario_gc': 'sum',
        'confianca_consumidor': 'last', 'desemprego': 'last', 'rendimento_medio': 'last',
        'confianca_empresarial': 'last', 'cambio_venda': 'last', 'divida_bruta_pib': 'last',
        'ipca': 'sum', 'pib_indice_dessaz': 'last', 'consumo_familias_indice_dessaz': 'last',
        'fbcf_indice_dessaz': 'last', 'industria_indice_dessaz': 'last'
    }
    df_trim = df_bcb.resample('Q').agg(agg)

    # IPCA geométrico
    if 'ipca_fator' in df_bcb.columns:
        df_trim['ipca_trimestral_geometrico'] = (df_bcb['ipca_fator'].resample('Q').prod() - 1) * 100

    # Inserir SELIC
    df_trim['selic_meta'] = selic_last
    df_trim['selic_media_trimestral'] = selic_media

    # Variações
    for col in ['pib_indice_dessaz', 'consumo_familias_indice_dessaz', 'fbcf_indice_dessaz',
                'industria_indice_dessaz', 'ibc_br']:
        if col in df_trim.columns:
            df_trim[f'{col}_var'] = df_trim[col].pct_change() * 100
    if 'pib_indice_dessaz_var' in df_trim.columns:
        df_trim['pib_var_12m'] = df_trim['pib_indice_dessaz_var'].rolling(4).sum()

    df_trim = df_trim.reset_index()

    # Remover trimestre incompleto
    ultimo_dia = df_bcb.index.max()
    tri_atual = ultimo_dia.to_period('Q')
    if ultimo_dia.date() < tri_atual.end_time.date():
        df_trim = df_trim[df_trim['data'].dt.to_period('Q') < tri_atual]
        print(f"{Cores.VERMELHO}Trimestre incompleto removido → {tri_atual}{Cores.FIM}")

    # Formatação de trimestre
    def fmt_tri(d):
        m = d.month
        return f"mar/{d.year}" if m==3 else f"jun/{d.year}" if m==6 else f"set/{d.year}" if m==9 else f"dez/{d.year}"
    df_trim['trimestre'] = df_trim['data'].apply(fmt_tri)
    df_trim['trimestre_curto'] = df_trim['data'].dt.to_period('Q').astype(str).str.replace('Q', 'T')
    df_trim = df_trim.dropna(subset=['pib_indice_dessaz_var']).round(4)
    
    cols = ['trimestre', 'trimestre_curto'] + [c for c in df_trim.columns if c not in ['data', 'trimestre', 'trimestre_curto']]
    df_trim = df_trim[cols]

    print(f"{Cores.VERDE}PRONTO! {len(df_trim)} trimestres → até {df_trim['trimestre'].iloc[-1]}{Cores.FIM}")
    return df_trim

# ====================== METADADOS ======================
METADADOS_SERIES = {
    'selic_meta': '% a.a. (meta Copom - fim de período)',
    'selic_media_trimestral': '% a.a. média trimestral',
    'ipca_trimestral_geometrico': 'IPCA trimestral (%)',
    'pib_indice_dessaz_var': 'Var. % PIB trimestral',
    'pib_var_12m': 'Var. % acum. 12 meses',
}

# ====================== FUNÇÕES DO MENU ======================
def mostrar_serie(df, series, originais):
    titulo("VER SÉRIE DETALHADA — 26 MÉTRICAS")
    print(f"{Cores.AMARELO}Legenda:{Cores.FIM} {Cores.ORIGINAL} BCB {Cores.FIM} {Cores.CALCULADA} Calculada{Cores.FIM}\n")
    for i, s in enumerate(series, 1):
        marcador = Cores.ORIGINAL if s in originais else Cores.CALCULADA
        nome = s.replace('_var', ' (var %)').replace('_indice_dessaz', '').replace('acumulada_trimestre', ' efetiva')
        unidade = METADADOS_SERIES.get(s, "")
        print(f"{marcador} {i:2d}. {Cores.NEGRITO}{nome:<48}{Cores.FIM} {Cores.AZUL}{unidade}{Cores.FIM}")
    try:
        num = int(input(f"\n{Cores.AMARELO}Número (1-{len(series)}) ou 0 voltar: {Cores.FIM}"))
        if num == 0 or num > len(series): return
        serie = series[num-1]
    except: return
    n = input(f"{Cores.AMARELO}Quantos trimestres? (padrão 12): {Cores.FIM}") or "12"
    n = int(n)
    dados = df[['trimestre', serie]].tail(n).copy()
    dados[serie] = pd.to_numeric(dados[serie], errors='coerce').round(3)
    origem = "Banco Central" if serie in originais else "Calculada"
    print(f"\n{Cores.VERDE}ÚLTIMOS {n} TRIMESTRES → {serie}{Cores.FIM}")
    print(f"{Cores.CIANO}Origem: {origem} | {METADADOS_SERIES.get(serie, 'N/A')}{Cores.FIM}\n")
    print(dados.to_string(index=False))
    input(f"\n{Cores.AZUL}Enter para voltar...{Cores.FIM}")

def mostrar_correlacao(df):
    titulo("CORRELAÇÃO COM PIB (padrão XP Investimentos)")
    indicadores = [
        ('consumo_familias_indice_dessaz_var', 'Consumo das famílias (% var.)'),
        ('industria_indice_dessaz_var', 'Indústria (% var.)'),
        ('ibc_br_var', 'IBC-Br (% var.)'),
        ('fbcf_indice_dessaz_var', 'Investimento - FBCF (% var.)'),
        ('ipca_trimestral_geometrico', 'IPCA trimestral (%)'),
        ('confianca_consumidor', 'Confiança do consumidor'),
        ('selic_media_trimestral', 'SELIC média trimestral (%)'),
        ('desemprego', 'Taxa de desemprego (%)'),
    ]
    cols = ['pib_indice_dessaz_var'] + [v for v, _ in indicadores]
    corr = df[cols].corr()['pib_indice_dessaz_var'].drop('pib_indice_dessaz_var', errors='ignore')
    resultados = [(n, corr[v]) for v, n in indicadores if v in corr.index]
    resultados.sort(key=lambda x: x[1], reverse=True)
    print(f"{Cores.VERDE}{Cores.NEGRITO}Correlação com PIB ({df['trimestre'].iloc[0]} → {df['trimestre'].iloc[-1]}){Cores.FIM}\n")
    for nome, valor in resultados:
        barra = Cores.BARRA * int(abs(valor)*40)
        cor = Cores.VERDE if valor >= 0.7 else Cores.VERDE if valor >= 0.4 else Cores.AZUL if valor >= 0.1 else Cores.CIANO if valor > -0.1 else Cores.AMARELO if valor > -0.4 else Cores.VERMELHO
        label = "Muito forte" if abs(valor) >= 0.7 else "Forte" if abs(valor) >= 0.4 else "Moderada" if abs(valor) >= 0.1 else "Fraca"
        print(f"{cor}{label:<12} {nome:<40} {valor:+.3f}  {barra}{Cores.FIM}")
    input(f"\n{Cores.AZUL}Enter...{Cores.FIM}")

def estatisticas(df):
    titulo("ESTATÍSTICAS — ÚLTIMOS 8 TRIMESTRES")
    cols = ['trimestre', 'pib_indice_dessaz_var', 'pib_var_12m', 'ipca_trimestral_geometrico',
            'selic_media_trimestral', 'selic_meta', 'desemprego', 'ibc_br_var']
    print(df[cols].tail(8).round(2).to_string(index=False))
    input(f"\n{Cores.AZUL}Enter...{Cores.FIM}")

def salvar_arquivos(df):
    titulo("EXPORTANDO ARQUIVOS")
    nome = f"PIB_Brasil_Pro_v2.5.6_{datetime.now():%Y%m%d_%H%M}"
    df.to_csv(f"{nome}.csv", index=False, encoding='utf-8-sig')
    df.to_excel(f"{nome}.xlsx", index=False)
    print(f"{Cores.VERDE}Exportado com sucesso!{Cores.FIM}")
    print(f"   → {nome}.csv")
    print(f"   → {nome}.xlsx")

def gerar_grafico_pdf(df):
    titulo("GERANDO PDF PROFISSIONAL")
    nome = f"PIB_Brasil_Pro_v2.5.6_{datetime.now():%Y%m%d_%H%M}"
    with PdfPages(f"{nome}.pdf") as pdf:
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 10))
        fig.suptitle('PIB BRASIL PRO v2.5.6 — Análise Macro', fontsize=16, fontweight='bold')
        ax1.plot(df['trimestre'], df['pib_indice_dessaz_var'], 'o-', color='#1f77b4', linewidth=2.5, label='PIB trimestral')
        ax1.set_title('Variação Trimestral do PIB (%)', fontsize=14)
        ax1.grid(True, alpha=0.3); ax1.axhline(0, color='black', linewidth=0.8); ax1.legend()
        ax2.plot(df['trimestre'], df['selic_meta'], label='SELIC Meta (Copom)', color='#d62728', linewidth=2.5)
        ax2.plot(df['trimestre'], df['selic_media_trimestral'], label='SELIC Média Trimestral', color='#ff7f0e', linewidth=2.5)
        ax2.set_title('SELIC: Meta vs Média Trimestral (% a.a.)', fontsize=14)
        ax2.legend(); ax2.grid(True, alpha=0.3)
        plt.tight_layout()
        pdf.savefig(fig, bbox_inches='tight')
        plt.close()
    print(f"{Cores.VERDE}PDF gerado: {nome}.pdf{Cores.FIM}")

# ====================== MENU PRINCIPAL ======================
def menu_principal(df):
    series = [c for c in df.columns if c not in ['trimestre', 'trimestre_curto', 'data']]
    originais = set(CODIGOS_BCB.keys())
    while True:
        titulo("PIB BRASIL PRO v2.5.6 — PAINEL MACRO OFICIAL")
        try:
            pib = df['pib_indice_dessaz_var'].iloc[-1]
            cor = Cores.VERDE if pib > 0 else Cores.VERMELHO
            tri = df['trimestre'].iloc[-1]
            selic_meta = df['selic_meta'].iloc[-1]
            print(f"{Cores.AZUL}Último PIB: {tri} → {cor}{pib:+.2f}%{Cores.FIM}")
            print(f"{Cores.VERDE}{Cores.NEGRITO}SELIC meta: {selic_meta:.2f}% a.a.{Cores.FIM}")
            print(f"{Cores.CIANO}Período: {df['trimestre'].iloc[0]} → {tri} ({len(df)} trimestres){Cores.FIM}")
        except: pass
        print(f"\n{Cores.NEGRITO}MENU:{Cores.FIM}")
        print("  1. Ver série detalhada")
        print("  2. Correlação com PIB")
        print("  3. Estatísticas")
        print("  4. Exportar CSV + Excel + PDF")
        print("  5. Sair")
        op = input(f"\n{Cores.NEGRITO}Escolha (1-5): {Cores.FIM}").strip()
        if op == '1': mostrar_serie(df, series, originais)
        elif op == '2': mostrar_correlacao(df)
        elif op == '3': estatisticas(df)
        elif op == '4':
            salvar_arquivos(df)
            gerar_grafico_pdf(df)
        elif op == '5':
            print(f"\n{Cores.VERDE}{Cores.NEGRITO}Sessão finalizada! Dashboard salvo com sucesso!{Cores.FIM}")
            time.sleep(3); limpar_tela(); break

# ====================== EXECUÇÃO ======================
if __name__ == "__main__":
    DATA_INICIO = '2016-01-01'
    DATA_FIM = datetime.now().strftime('%Y-%m-%d')
    CODIGOS_BCB = {
        'ibc_br': 24363, 'pib_indice_dessaz': 22109, 'consumo_familias_indice_dessaz': 22110,
        'fbcf_indice_dessaz': 22113, 'industria_indice_dessaz': 22106, 'vendas_varejo': 1455,
        'confianca_consumidor': 4393, 'desemprego': 24369, 'rendimento_medio': 24379,
        'confianca_empresarial': 7415, 'cambio_venda': 3698, 'balanca_comercial': 22707,
        'ipca': 433, 'selic_meta': 432,
        'divida_bruta_pib': 13762, 'arrecadacao_federal': 13621, 'resultado_primario_gc': 5793,
    }
    df_bruto = baixar_dados_bcb(DATA_INICIO, DATA_FIM, CODIGOS_BCB)
    if df_bruto is not None and not df_bruto.empty:
        df_final = tratar_dados(df_bruto)
        menu_principal(df_final)
    else:
        print(f"\n{Cores.VERMELHO}Erro ao carregar dados do BCB.{Cores.FIM}")
        input("Enter para sair...")