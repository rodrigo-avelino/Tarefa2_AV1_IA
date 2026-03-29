import numpy as np
from modelos_classificacao import GaussianoRegularizadoFriedman

class KFoldCrossValidation:
    def __init__(self, K=5):
        """
        K = Número de blocos (folds). 5 ou 10 são os padrões da literatura.
        Usaremos 5 para ser mais rápido, já que temos 50.000 amostras.
        """
        self.K = K
        
    def _calcular_acuracia(self, y_true_onehot, y_pred_indices):
        # Transforma o One-Hot de volta para índices (0 a C-1) para comparar
        y_true_indices = np.argmax(y_true_onehot, axis=0)
        # Taxa de acerto (Acurácia)
        return np.mean(y_true_indices == y_pred_indices)
        
    def encontrar_melhor_lambda(self, lambdas, X, Y):
        N = X.shape[1]
        
        # Embaralha os índices antes de dividir em Folds
        indices = np.random.permutation(N)
        
        # Divide os índices em K blocos (folds) o mais iguais possível
        tamanho_fold = N // self.K
        folds = []
        for i in range(self.K):
            inicio = i * tamanho_fold
            # No último fold, pega todo o resto que sobrou
            fim = (i + 1) * tamanho_fold if i != (self.K - 1) else N
            folds.append(indices[inicio:fim])
            
        resultados = {}
        melhor_lambda = None
        melhor_acuracia = -1.0
        
        print(f"Iniciando K-Fold (K={self.K}) para os {len(lambdas)} valores de lambda...")
        
        for l in lambdas:
            acuracias_k_rodadas = []
            
            for i in range(self.K):
                # O bloco i é para validação
                idx_val = folds[i]
                
                # Os outros blocos (j != i) são agrupados para treino
                idx_train = np.hstack([folds[j] for j in range(self.K) if j != i])
                
                # Fatiamento das matrizes bayesianas (colunas)
                X_train, Y_train = X[:, idx_train], Y[:, idx_train]
                X_val, Y_val = X[:, idx_val], Y[:, idx_val]
                
                # Instancia e treina o modelo para o lambda atual
                modelo = GaussianoRegularizadoFriedman(lambda_val=l)
                modelo.fit(X_train, Y_train)
                
                # Predição e cálculo da acurácia
                y_pred = modelo.predict(X_val)
                acc = self._calcular_acuracia(Y_val, y_pred)
                acuracias_k_rodadas.append(acc)
                
            # Acurácia final do lambda é a média dos K testes
            media_acc = np.mean(acuracias_k_rodadas)
            resultados[l] = media_acc
            
            print(f"Lambda = {l:<5} | Acurácia Média = {media_acc:.4f}")
            
            if media_acc > melhor_acuracia:
                melhor_acuracia = media_acc
                melhor_lambda = l
                
        print(f"\n=> Melhor Lambda encontrado: {melhor_lambda} (Acurácia: {melhor_acuracia:.4f})")
        return melhor_lambda, resultados

class MonteCarloClassificacao:
    def __init__(self, R=500, test_size=0.20):
        """
        R: Número de rodadas da simulação de Monte Carlo.
        test_size: Percentagem de dados para teste (20%).
        """
        self.R = R
        self.test_size = test_size
        
    def _calcular_acuracia(self, y_true_onehot, y_pred_indices, formato):
        # O eixo do argmax muda dependendo da disposição da matriz
        if formato == 'bayes':
            y_true_indices = np.argmax(y_true_onehot, axis=0) # Classes nas linhas, Amostras nas colunas
        else:
            y_true_indices = np.argmax(y_true_onehot, axis=1) # Amostras nas linhas, Classes nas colunas
            
        return np.mean(y_true_indices == y_pred_indices)
        
    def avaliar_modelo(self, modelo, X, Y, formato='bayes'):
        # Identifica a quantidade total de amostras (N) com base no formato
        N = X.shape[1] if formato == 'bayes' else X.shape[0]
        split_idx = int(N * (1 - self.test_size))
        
        acuracias = []
        
        for i in range(self.R):
            # Embaralha os índices em cada rodada
            indices = np.random.permutation(N)
            idx_train = indices[:split_idx]
            idx_test = indices[split_idx:]
            
            # Fatiamento dinâmico respeitando as exigências matemáticas de cada modelo
            if formato == 'bayes':
                X_train, X_test = X[:, idx_train], X[:, idx_test]
                Y_train, Y_test = Y[:, idx_train], Y[:, idx_test]
            else:
                X_train, X_test = X[idx_train], X[idx_test]
                Y_train, Y_test = Y[idx_train], Y[idx_test]
                
            # Treino e Predição
            modelo.fit(X_train, Y_train)
            y_pred = modelo.predict(X_test)
            
            # Cálculo e registo da acurácia
            acc = self._calcular_acuracia(Y_test, y_pred, formato)
            acuracias.append(acc)
            
        return acuracias