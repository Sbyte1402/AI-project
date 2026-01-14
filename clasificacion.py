import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import RobustScaler, OneHotEncoder
from sklearn.metrics import accuracy_score, confusion_matrix, log_loss, classification_report

# ==========================================
# 1. FUNCIONES AUXILIARES (SOFTMAX Y GRADIENTE)
# ==========================================

def softmax_stable(z):
    """Softmax numéricamente estable."""
    z_shifted = z - np.max(z, axis=1, keepdims=True)
    exp_z = np.exp(z_shifted)
    return exp_z / np.sum(exp_z, axis=1, keepdims=True)

def compute_gradient(X, Y_onehot, Theta, lambda_param):
    """Calcula gradiente con regularización L2 (excluyendo bias)."""
    m = X.shape[0]
    Y_pred = softmax_stable(np.dot(X, Theta))
    error = Y_pred - Y_onehot
    
    # Gradiente promedio del lote
    grads = (1 / m) * np.dot(X.T, error)
    
    # Regularización L2 (fila 0 es bias, no se regulariza)
    reg_term = (lambda_param / m) * Theta
    reg_term[0, :] = 0 
    
    return grads + reg_term

def get_minibatches(X, y, batch_size):
    """Generador de mini-lotes con barajado (shuffling)."""
    m = X.shape[0]
    indices = np.arange(m)
    np.random.shuffle(indices)
    
    for start_idx in range(0, m, batch_size):
        end_idx = min(start_idx + batch_size, m)
        batch_indices = indices[start_idx:end_idx]
        yield X[batch_indices], y[batch_indices]

# ==========================================
# 2. OPTIMIZADORES (MINI-BATCH)
# ==========================================

def adamax_minibatch(X, Y, alpha, batch_size, beta1, beta2, maxEpochs, lambda_param):
    m, n = X.shape
    k = Y.shape[1]
    
    THETA = np.zeros((n, k))
    mt = np.zeros((n, k))
    ut = np.zeros((n, k))
    epsilon = 1e-8
    global_step = 0
    
    print(f"   [Adamax] Entrenando con Mini-lotes (Batch Size: {batch_size})...")
    
    for epoch in range(1, maxEpochs + 1):
        for X_batch, Y_batch in get_minibatches(X, Y, batch_size):
            global_step += 1
            grads = compute_gradient(X_batch, Y_batch, THETA, lambda_param)
            
            mt = beta1 * mt + (1 - beta1) * grads
            ut = np.maximum(beta2 * ut, np.abs(grads))
            step_size = alpha / (1 - beta1**global_step)
            
            THETA = THETA - step_size * (mt / (ut + epsilon))
            
    return THETA

def lion_minibatch(X, Y, alpha, batch_size, beta1, beta2, maxEpochs, lambda_param):
    m, n = X.shape
    k = Y.shape[1]
    
    THETA = np.zeros((n, k))
    momentum = np.zeros((n, k))
    
    print(f"   [Lion]   Entrenando con Mini-lotes (Batch Size: {batch_size})...")
    
    for epoch in range(1, maxEpochs + 1):
        for X_batch, Y_batch in get_minibatches(X, Y, batch_size):
            grads = compute_gradient(X_batch, Y_batch, THETA, lambda_param)
            
            # Interpolación y actualización con Signo
            update = beta1 * momentum + (1 - beta1) * grads
            THETA = THETA - alpha * np.sign(update)
            momentum = beta2 * momentum + (1 - beta2) * grads
            
    return THETA

# ==========================================
# 3. CARGA DE DATOS
# ==========================================

# 1 = Breast Cancer, 2 = Dermatology
DATASET_OPTION = 2

try:
    if DATASET_OPTION == 1:
        print("\n=== DATASET: BREAST CANCER ===")
        df = pd.read_csv('cancer_dataset.dat', header=None)
        X_raw = df.iloc[:, :-1].values
        Y_raw = df.iloc[:, -1].values
        if isinstance(Y_raw[0], str): Y_raw = np.where(Y_raw == 'M', 1, 0)

    elif DATASET_OPTION == 2:
        print("\n=== DATASET: DERMATOLOGY ===")
        df = pd.read_csv('dermatology.dat', header=None, na_values='?', sep='\s+|,', engine='python')
        df = df.fillna(df.mean())
        X_raw = df.iloc[:, :-1].values
        Y_raw = df.iloc[:, -1].values
        Y_raw = Y_raw - 1 # Ajuste clases 1-6 a 0-5

except FileNotFoundError:
    print("ERROR: Archivo no encontrado.")
    exit()

# Split & Scale
X_train_raw, X_test_raw, y_train_labels, y_test_labels = train_test_split(
    X_raw, Y_raw, test_size=0.40, random_state=42, stratify=Y_raw
)

scaler = RobustScaler()
X_train_scaled = scaler.fit_transform(X_train_raw)
X_test_scaled = scaler.transform(X_test_raw)

# Agregar Bias
X_train = np.hstack((np.ones((X_train_scaled.shape[0], 1)), X_train_scaled))
X_test = np.hstack((np.ones((X_test_scaled.shape[0], 1)), X_test_scaled))

# One Hot Encoding
encoder = OneHotEncoder(sparse_output=False, categories='auto')
y_train_onehot = encoder.fit_transform(y_train_labels.reshape(-1, 1))

# ==========================================
# 4. ENTRENAMIENTO
# ==========================================

BATCH_SIZE = 32
EPOCHS = 1000
LAMBDA = 0.01

# Entrenamiento
theta_adamax = adamax_minibatch(X_train, y_train_onehot, 0.005, BATCH_SIZE, 0.9, 0.999, EPOCHS, LAMBDA)
theta_lion = lion_minibatch(X_train, y_train_onehot, 0.0005, BATCH_SIZE, 0.9, 0.99, EPOCHS, LAMBDA)

# ==========================================
# 5. REPORTE TEXTUAL (SIN GRÁFICAS)
# ==========================================

def imprimir_metricas_texto(nombre, theta, X_test, y_test_real):
    # Predicciones
    y_probs = softmax_stable(np.dot(X_test, theta))
    y_pred = np.argmax(y_probs, axis=1)
    
    # Cálculos
    loss = log_loss(y_test_real, y_probs, labels=np.unique(y_test_real))
    acc = accuracy_score(y_test_real, y_pred)
    cm = confusion_matrix(y_test_real, y_pred)
    cr = classification_report(y_test_real, y_pred)
    
    print(f"\n{'='*60}")
    print(f" ALGORITMO: {nombre.upper()}")
    print(f"{'='*60}")
    
    print(f"\n--- 1. MÉTRICAS GENERALES ---")
    print(f"Accuracy:      {acc:.4f}")
    print(f"Cross Entropy: {loss:.4f}")
    
    print(f"\n--- 2. MATRIZ DE CONFUSIÓN ---")
    print(cm)
    
    print(f"\n--- 3. REPORTE DE CLASIFICACIÓN ---")
    print(cr)
    
    print(f"\n--- 4. THETA (Pesos aprendidos) ---")
    print(f"Shape: {theta.shape}")
    print(theta)
    print(f"{'='*60}\n")

# Imprimir Resultados
imprimir_metricas_texto("Adamax (Mini-batch)", theta_adamax, X_test, y_test_labels)
imprimir_metricas_texto("Lion (Mini-batch)", theta_lion, X_test, y_test_labels)