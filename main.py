import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap

# Importando as classes dos nossos outros arquivos
from validacao_classificacao import KFoldCrossValidation, MonteCarloClassificacao
from modelos_classificacao import (
    MQOClassificador, 
    GaussianoTradicional, 
    GaussianoCovIguais, 
    GaussianoMatrizAgregada, 
    GaussianoNaiveBayes, 
    GaussianoRegularizadoFriedman
)

# ==============================================================================
# 1. Carregamento e Organização dos Dados
# ==============================================================================
print("Carregando o dataset de EMG...")

data = np.loadtxt("EMGsDataset (2).csv", delimiter=',')

X_raw = data[0:2, :]  
y_raw = data[2, :]    

N = X_raw.shape[1] 
p = X_raw.shape[0] 
C = 5              

y_indices = (y_raw - 1).astype(int)
Y_onehot = np.zeros((N, C))
Y_onehot[np.arange(N), y_indices] = 1

X_mqo = X_raw.T       
Y_mqo = Y_onehot      

X_bayes = X_raw       
Y_bayes = Y_onehot.T  

print(f"-> Dados carregados! Total de amostras: {N}")

# ==============================================================================
# 2. Visualização Inicial dos Dados
# ==============================================================================
print("\nGerando gráfico de espalhamento por categoria...")

nomes_classes = [
    'Neutro', 'Sorriso', 'Sobrancelhas levantadas', 'Surpreso', 'Rabugento' 
]
cores_classes = ['#808080', '#00FF00', '#0000FF', '#FF8C00', '#FF0000'] 

plt.figure(figsize=(10, 6))

for i in range(C):
    idx = np.where(y_raw == (i + 1))[0]
    plt.scatter(X_raw[0, idx], X_raw[1, idx], 
                c=cores_classes[i], label=nomes_classes[i], 
                alpha=0.7, s=25, 
                edgecolors='#2F4F4F', linewidths=0.3) 

plt.title('Dispersão dos Sinais de EMG por Expressão Facial')
plt.xlabel('Sensor 1: Corrugador do Supercílio (ADC)')
plt.ylabel('Sensor 2: Zigomático Maior (ADC)')
plt.legend(title="Expressões Faciais", markerscale=1.5, loc='upper right')
plt.grid(True, linestyle='--', alpha=0.6)

x_min_lim, x_max_lim = 0, X_raw[0].max() * 1.05
y_min_lim, y_max_lim = 0, X_raw[1].max() * 1.05
plt.xlim(left=x_min_lim, right=x_max_lim)
plt.ylim(bottom=y_min_lim, top=y_max_lim)

plt.tight_layout()
plt.savefig('figura1_espalhamento_classes.png', dpi=300)
print("-> Gráfico salvo como 'figura1_espalhamento_classes.png'.")

# ==============================================================================
# 3. K-Fold Cross Validation para o Hiperparâmetro Lambda (Friedman)
# ==============================================================================
print("\n" + "="*80)
print("Buscando o Lambda ideal para o Modelo de Friedman (K-Fold = 5)")
print("="*80)

lambdas_teste = [0, 0.001, 0.01, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1] 

kfold = KFoldCrossValidation(K=5)
lambda_ideal, resultados_lambdas = kfold.encontrar_melhor_lambda(lambdas_teste, X_bayes, Y_bayes)

val_lambdas = list(resultados_lambdas.keys())
val_acuracias = list(resultados_lambdas.values())

plt.figure(figsize=(10, 6))
plt.plot(val_lambdas, val_acuracias, marker='o', linestyle='-', color='indigo', linewidth=2, label='Acurácia Média')
plt.plot(lambda_ideal, resultados_lambdas[lambda_ideal], marker='*', color='red', markersize=15, label=f'Melhor $\lambda$ = {lambda_ideal}')

plt.title('Otimização do Hiperparâmetro $\lambda$ via Validação Cruzada (K=5)')
plt.xlabel('Valores de $\lambda$')
plt.ylabel('Acurácia Média')
plt.grid(True, linestyle='--', alpha=0.7)
plt.legend()
plt.tight_layout()
plt.savefig('figura2_kfold_lambda.png', dpi=300)
print("-> Gráfico salvo como 'figura2_kfold_lambda.png'.")

# ==============================================================================
# 4. Declaração e Treinamento dos 6 Modelos
# ==============================================================================
print("\nDeclarando e treinando os estimadores globais...")

modelo_mqo = MQOClassificador() 

modelos_bayesianos = {
    "Gaussiano Tradicional": GaussianoTradicional(), 
    "Gaussiano (Cov. Iguais)": GaussianoCovIguais(), 
    "Gaussiano (Cov. Agregada)": GaussianoMatrizAgregada(), 
    "Bayes Ingênuo (Naive Bayes)": GaussianoNaiveBayes(), 
    f"Gaussiano Regularizado (Friedman: {lambda_ideal})": GaussianoRegularizadoFriedman(lambda_ideal) 
}

modelo_mqo.fit(X_mqo, Y_mqo)
for nome, modelo in modelos_bayesianos.items():
    modelo.fit(X_bayes, Y_bayes)

# ==============================================================================
# 5. Simulação de Monte Carlo (500 Rodadas)
# ==============================================================================
print("\n" + "="*95)
print("Iniciando a Simulação de Monte Carlo (500 rodadas). Isto pode levar algum tempo...")
print("="*95)

validador_mc = MonteCarloClassificacao(R=500, test_size=0.20)
resultados_mc = {}

print("A avaliar: MQO Tradicional...")
resultados_mc["MQO Tradicional"] = validador_mc.avaliar_modelo(modelo_mqo, X_mqo, Y_mqo, formato='mqo')

for nome, modelo in modelos_bayesianos.items():
    print(f"A avaliar: {nome}...")
    resultados_mc[nome] = validador_mc.avaliar_modelo(modelo, X_bayes, Y_bayes, formato='bayes')

# ==============================================================================
# 6. Resultados, Estatísticas e Gráficos Visuais
# ==============================================================================
print("\n" + "="*105)
print("TABELA FINAL: Resultados de Acurácia (Taxa de Acerto)")
print("="*105)
print(f"{'Modelos':<50} | {'Média':<8} | {'Desv. Pad':<10} | {'Máximo':<8} | {'Mínimo':<8}")
print("-" * 105)

nomes_modelos = list(resultados_mc.keys())
dados_boxplot = []

for nome in nomes_modelos:
    acuracias = resultados_mc[nome]
    dados_boxplot.append(acuracias)
    
    media = np.mean(acuracias)
    desvio = np.std(acuracias)
    maximo = np.max(acuracias)
    minimo = np.min(acuracias)
    
    print(f"{nome:<50} | {media:<8.4f} | {desvio:<10.4f} | {maximo:<8.4f} | {minimo:<8.4f}")
print("-" * 105)

plt.figure(figsize=(14, 8))
plt.boxplot(dados_boxplot, labels=nomes_modelos, patch_artist=True, boxprops=dict(facecolor='lightgreen'))
plt.title('Distribuição Empírica da Acurácia de Classificação (Monte Carlo)')
plt.ylabel('Acurácia Global')
plt.tick_params(axis='x', rotation=30) 
plt.grid(True, linestyle='--', alpha=0.5)
plt.tight_layout()
plt.savefig('figura3_boxplot_acuracia.png', dpi=300)
print("-> Boxplot salvo como 'figura3_boxplot_acuracia.png'.")

# ==============================================================================
# 7. Plotagem das Superfícies e Fronteiras de Decisão
# ==============================================================================
print("\nGerando as superfícies de decisão com fronteiras desenhadas...")

import matplotlib.lines as mlines 

xx, yy = np.meshgrid(np.linspace(x_min_lim, x_max_lim, 1000),
                     np.linspace(y_min_lim, y_max_lim, 1000))

grade_mqo = np.c_[xx.ravel(), yy.ravel()]      
grade_bayes = np.c_[xx.ravel(), yy.ravel()].T  

# Mude de (2, 3) para (3, 2) e ajuste o tamanho para ficar mais vertical
fig, axs = plt.subplots(3, 2, figsize=(10, 14))
axs = axs.flatten()

todos_modelos = {"MQO Tradicional": modelo_mqo}
todos_modelos.update(modelos_bayesianos)

cmap_fundo = ListedColormap(cores_classes)
niveis = np.arange(-0.5, C, 1)

for idx, (nome, modelo) in enumerate(todos_modelos.items()):
    ax = axs[idx]
    
    if "MQO" in nome:
        Z = modelo.predict(grade_mqo)
    else:
        Z = modelo.predict(grade_bayes)
        
    Z = Z.reshape(xx.shape)
    
    ax.contourf(xx, yy, Z, levels=niveis, cmap=cmap_fundo, alpha=0.4)
    ax.contour(xx, yy, Z, levels=niveis, colors='black', linewidths=0.8, alpha=0.8)
    
    for i in range(C):
        idx_pontos = np.where(y_raw == (i + 1))[0]
        np.random.shuffle(idx_pontos)
        idx_pontos = idx_pontos[:1000] 
        
        ax.scatter(X_raw[0, idx_pontos], X_raw[1, idx_pontos], 
                   c=cores_classes[i], s=10, edgecolors='k', linewidths=0.2)

    ax.set_title(nome, fontsize=12, fontweight='bold')
    ax.set_xlim(x_min_lim, x_max_lim)
    ax.set_ylim(y_min_lim, y_max_lim)
    ax.set_xticks([]) 
    ax.set_yticks([])

plt.suptitle('Fronteiras e Superfícies de Decisão dos Estimadores', fontsize=18, y=0.98)

legend_handles = [mlines.Line2D([], [], color=cores_classes[i], marker='o', linestyle='None', 
                                markersize=10, markeredgecolor='k', label=nomes_classes[i]) for i in range(C)]

fig.legend(handles=legend_handles, loc='lower center', ncol=5, title="Classes de Expressão Facial", fontsize=12, title_fontsize=13)

plt.tight_layout(rect=[0, 0.1, 1, 0.95])
plt.savefig('figura4_superficies_decisao.png', dpi=300, bbox_inches='tight')
print("-> Superfícies salvas como 'figura4_superficies_decisao.png'.\n")

plt.show()