import numpy as np

# ==============================================================================
# MODELO MQO CLASSIFICADOR
# ==============================================================================
class MQOClassificador:
    """
    Modelo MQO para Classificação.
    Requisito: X em R^(N x p) e Y em R^(N x C) (One-Hot Encoded)
    """
    def __init__(self):
        self.W = None
        
    def fit(self, X, Y):
        N = X.shape[0]
        # Adiciona o intercepto (coluna de 1s)
        X_ext = np.hstack((np.ones((N, 1)), X))
        # W = (X^T * X)^(-1) * X^T * Y
        self.W = np.linalg.inv(X_ext.T @ X_ext) @ X_ext.T @ Y
        
    def predict(self, X):
        N = X.shape[0]
        X_ext = np.hstack((np.ones((N, 1)), X))
        # Predição contínua
        Y_pred = X_ext @ self.W
        # Critério de Decisão: Maior valor dita a classe
        return np.argmax(Y_pred, axis=1)

# ==============================================================================
# CLASSE BASE PARA OS MODELOS GAUSSIANOS
# ==============================================================================
class BaseGaussiano:
    """
    Função Discriminante Bayesiana MAP (Maximum A Posteriori).
    Requisito: X em R^(p x N) e Y em R^(C x N)
    """
    def __init__(self):
        self.priors = None
        self.mu = None
        self.covs = None 
        self.C = None
        
    def predict(self, X):
        N_test = X.shape[1]
        preds = np.zeros((self.C, N_test))
        
        for i in range(self.C):
            mu_i = self.mu[:, i].reshape(-1, 1)
            cov_i = self.covs[i]
            
            # --- SOLUÇÃO DO PROFESSOR: Pseudoinversa (Moore-Penrose) ---
            inv_cov = np.linalg.pinv(cov_i)
            
            # Para evitar log(0) em matrizes singulares, calculamos o pseudo-determinante
            # (produto apenas dos autovalores que são estritamente maiores que zero)
            autovalores = np.linalg.eigvalsh(cov_i)
            autovalores_validos = autovalores[autovalores > 1e-12]
            det_cov = np.prod(autovalores_validos)
            # ------------------------------------------------------------
            
            diff = X - mu_i
            quad_term = np.sum(diff * (inv_cov @ diff), axis=0)
            
            # Função g_i(x)
            preds[i, :] = -0.5 * quad_term - 0.5 * np.log(det_cov) + np.log(self.priors[i])
            
        return np.argmax(preds, axis=0)

# ==============================================================================
# VARIAÇÕES DOS CLASSIFICADORES GAUSSIANOS
# ==============================================================================
class GaussianoTradicional(BaseGaussiano):
    def fit(self, X, Y):
        p, N = X.shape
        self.C = Y.shape[0]
        self.priors = np.zeros(self.C)
        self.mu = np.zeros((p, self.C))
        self.covs = []
        
        for i in range(self.C):
            idx = np.where(Y[i, :] == 1)[0]
            Xi = X[:, idx]
            self.priors[i] = Xi.shape[1] / N
            self.mu[:, i] = np.mean(Xi, axis=1)
            self.covs.append(np.cov(Xi))

class GaussianoCovIguais(BaseGaussiano):
    def fit(self, X, Y):
        p, N = X.shape
        self.C = Y.shape[0]
        self.priors = np.zeros(self.C)
        self.mu = np.zeros((p, self.C))
        
        # Conforme o slide: Matriz única usando TODO o conjunto de treinamento
        cov_global = np.cov(X)
        self.covs = [cov_global] * self.C 
        
        for i in range(self.C):
            idx = np.where(Y[i, :] == 1)[0]
            Xi = X[:, idx]
            self.priors[i] = Xi.shape[1] / N
            self.mu[:, i] = np.mean(Xi, axis=1)

class GaussianoMatrizAgregada(BaseGaussiano):
    def fit(self, X, Y):
        p, N = X.shape
        self.C = Y.shape[0]
        self.priors = np.zeros(self.C)
        self.mu = np.zeros((p, self.C))
        cov_agregada = np.zeros((p, p))
        
        for i in range(self.C):
            idx = np.where(Y[i, :] == 1)[0]
            Xi = X[:, idx]
            prior = Xi.shape[1] / N
            
            self.priors[i] = prior
            self.mu[:, i] = np.mean(Xi, axis=1)
            # Soma ponderada com a probabilidade a priori
            cov_agregada += prior * np.cov(Xi)
            
        self.covs = [cov_agregada] * self.C

class GaussianoNaiveBayes(BaseGaussiano):
    def fit(self, X, Y):
        p, N = X.shape
        self.C = Y.shape[0]
        self.priors = np.zeros(self.C)
        self.mu = np.zeros((p, self.C))
        self.covs = []
        
        for i in range(self.C):
            idx = np.where(Y[i, :] == 1)[0]
            Xi = X[:, idx]
            self.priors[i] = Xi.shape[1] / N
            self.mu[:, i] = np.mean(Xi, axis=1)
            
            cov_i = np.cov(Xi)
            # Apenas os dados na diagonal principal, conforme o slide
            cov_naive = np.diag(np.diag(cov_i))
            self.covs.append(cov_naive)

class GaussianoRegularizadoFriedman(BaseGaussiano):
    def __init__(self, lambda_val):
        super().__init__()
        self.lambda_val = lambda_val
        
    def fit(self, X, Y):
        p, N = X.shape
        self.C = Y.shape[0]
        self.priors = np.zeros(self.C)
        self.mu = np.zeros((p, self.C))
        self.covs = []
        
        covs_individuais = []
        cov_agregada = np.zeros((p, p))
        nis = [] # Guardando n_i para a equação
        
        # Etapa 1: Calcula tudo e monta a matriz agregada
        for i in range(self.C):
            idx = np.where(Y[i, :] == 1)[0]
            Xi = X[:, idx]
            ni = Xi.shape[1]
            nis.append(ni)
            
            prior = ni / N
            self.priors[i] = prior
            self.mu[:, i] = np.mean(Xi, axis=1)
            
            cov_i = np.cov(Xi)
            covs_individuais.append(cov_i)
            cov_agregada += prior * cov_i
            
        # Etapa 2: Aplica a fórmula exata do slide para cada classe
        for i in range(self.C):
            ni = nis[i]
            lamb = self.lambda_val
            
            numerador = (1 - lamb) * (ni * covs_individuais[i]) + (lamb * N * cov_agregada)
            denominador = (1 - lamb) * ni + lamb * N
            
            cov_reg = numerador / denominador
            self.covs.append(cov_reg)