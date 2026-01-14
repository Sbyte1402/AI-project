import numpy as np
import pandas as pd
import scipy.io
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import RobustScaler, StandardScaler, PolynomialFeatures
from sklearn.metrics import r2_score, mean_squared_error

# ==========================================
# 1. FUNCIONES MATEMÁTICAS Y GRADIENTE
# ==========================================

def model(A, THETA):
    return A.dot(THETA)

def cost(A, THETA, Y):
    m = len(Y)
    Yh = model(A, THETA)
    error = Yh - Y
    return (1 / (2 * m)) * np.sum(error**2)

def gradient(A, THETA, Y, lambda_param):
    m = len(Y)
    Yh = model(A, THETA)
    error = Yh - Y
    
    # Gradiente base
    grads = (1 / m) * A.T.dot(error)
    
    # Regularización L2, excluyendo Bias (fila 0)
    reg_term = (lambda_param / m) * THETA
    reg_term[0, :] = 0 
    
    return grads + reg_term

def create_mini_batches(X, y, batch_size):
    """
    Genera mini-lotes aleatorios para cada época.
    """
    m = X.shape[0]
    indices = np.arange(m)
    np.random.shuffle(indices)
    
    for start_idx in range(0, m, batch_size):
        end_idx = min(start_idx + batch_size, m)
        batch_indices = indices[start_idx:end_idx]
        yield X[batch_indices], y[batch_indices]

# ==========================================
# 2. ALGORITMOS DE OPTIMIZACIÓN (MINI-BATCH)
# ==========================================

def adamax_minibatch(X, Y, alpha, batch_size, beta1, beta2, maxEpochs, lambda_param):
    m, n = X.shape; _, k = Y.shape
    THETA = np.zeros((n, k))
    mt = np.zeros((n, k))
    ut = np.zeros((n, k))
    epsilon = 1e-8
    
    print(f"   [Adamax] Mini-batch ({batch_size})... Alpha={alpha}, Epocas={maxEpochs}")
    
    global_step = 0 # Contador global de actualizaciones
    
    for epoch in range(1, maxEpochs + 1):
        # Iterar sobre mini-lotes
        for X_batch, Y_batch in create_mini_batches(X, Y, batch_size):
            global_step += 1
            
            grads = gradient(X_batch, THETA, Y_batch, lambda_param)
            
            # Actualización Adamax
            mt = beta1 * mt + (1 - beta1) * grads
            ut = np.maximum(beta2 * ut, np.abs(grads))
            
            # El paso depende del contador global
            step_size = alpha / (1 - beta1**global_step)
            
            THETA = THETA - step_size * (mt / (ut + epsilon))
            
    return THETA

def lion_minibatch(X, Y, alpha, batch_size, beta1, beta2, maxEpochs, lambda_param):
    m, n = X.shape; _, k = Y.shape
    THETA = np.zeros((n, k))
    momentum = np.zeros((n, k))
    
    print(f"   [Lion]   Mini-batch ({batch_size})... Alpha={alpha}, Epocas={maxEpochs}")
    
    for epoch in range(1, maxEpochs + 1):
        # Iterar sobre mini-lotes
        for X_batch, Y_batch in create_mini_batches(X, Y, batch_size):
            
            grads = gradient(X_batch, THETA, Y_batch, lambda_param)
            
            # Interpolación simbólica
            update = beta1 * momentum + (1 - beta1) * grads
            
            # Actualización con Signo
            THETA = THETA - alpha * np.sign(update)
            
            # Actualizar momentum
            momentum = beta2 * momentum + (1 - beta2) * grads
            
    return THETA

# ==========================================
# 3. CARGA Y PREPROCESAMIENTO
# ==========================================

# --- CONFIGURACIÓN DE DATASET ---
# 1 = ENB2012 (Excel)
# 2 = Engine (Mat)
DATASET_OPTION = 2 

X_raw = None; Y_raw = None
poly_degree = 2

try:
    if DATASET_OPTION == 1:
        print("\n=== CARGANDO DATASET: ENB2012 (Eficiencia Energética) ===")
        df = pd.read_excel('ENB2012_data.xlsx')
        X_raw = df.iloc[:, :8].values
        Y_raw = df.iloc[:, 8:10].values
        poly_degree = 3
        BATCH_SIZE = 32

    elif DATASET_OPTION == 2:
        print("\n=== CARGANDO DATASET: ENGINE (Comportamiento Motor) ===")
        mat_data = scipy.io.loadmat('engine_dataset.mat')
        keys = [k for k in mat_data.keys() if not k.startswith('_')]
        X_raw = mat_data[keys[0]]; Y_raw = mat_data[keys[1]]
        if X_raw.shape[0] < X_raw.shape[1]: X_raw = X_raw.T
        if Y_raw.shape[0] < Y_raw.shape[1]: Y_raw = Y_raw.T
        poly_degree = 2
        BATCH_SIZE = 32

except FileNotFoundError:
    print("ERROR: Archivo no encontrado.")
    exit()

# Split 60/40
X_train_raw, X_test_raw, y_train_raw, y_test_raw = train_test_split(X_raw, Y_raw, test_size=0.40, random_state=42)

# Polynomial Features (Clave para R2 > 0.95)
poly = PolynomialFeatures(degree=poly_degree, include_bias=False)
X_train_poly = poly.fit_transform(X_train_raw)
X_test_poly = poly.transform(X_test_raw)

# Scaling X
scaler_x = RobustScaler()
X_train_scaled = scaler_x.fit_transform(X_train_poly)
X_test_scaled = scaler_x.transform(X_test_poly)

# Bias
X_train = np.hstack((np.ones((X_train_scaled.shape[0], 1)), X_train_scaled))
X_test = np.hstack((np.ones((X_test_scaled.shape[0], 1)), X_test_scaled))

# Scaling Y (Crítico para optimizadores)
scaler_y = StandardScaler()
y_train = scaler_y.fit_transform(y_train_raw)

# ==========================================
# 4. ENTRENAMIENTO
# ==========================================

# Al usar mini-batches, hay muchas más actualizaciones por época,
# por lo que a veces se requieren menos épocas totales o un alpha más cuidado.
EPOCHS = 2000 
LAMBDA = 1e-6

print(f"\nConfiguración: Mini-Batch Size = {BATCH_SIZE}")

# --- ADAMAX ---
theta_adamax = adamax_minibatch(
    X_train, y_train, 
    alpha=0.002, 
    batch_size=BATCH_SIZE,
    beta1=0.9, beta2=0.999, 
    maxEpochs=EPOCHS, lambda_param=LAMBDA
)

# --- LION ---
theta_lion = lion_minibatch(
    X_train, y_train, 
    alpha=0.0005, 
    batch_size=BATCH_SIZE,
    beta1=0.9, beta2=0.99, 
    maxEpochs=EPOCHS, lambda_param=LAMBDA
)

# ==========================================
# 5. REPORTE DE RESULTADOS
# ==========================================

def reporte_meta_5_1(nombre_algoritmo, theta, X_test_proc, y_test_real):
    # Predicción y des-escalado
    y_pred_scaled = model(X_test_proc, theta)
    y_pred_final = scaler_y.inverse_transform(y_pred_scaled)
    
    # Métricas
    sse = np.sum((y_test_real - y_pred_final)**2)
    mse = mean_squared_error(y_test_real, y_pred_final)
    rmse = np.sqrt(mse)
    r2 = r2_score(y_test_real, y_pred_final)
    
    print(f"\nResultados: {nombre_algoritmo.upper()} (Mini-Batch)")
    print("-" * 40)
    print(f"Métricas (Test 40%):")
    print(f" > SSE:  {sse:.4f}")
    print(f" > MSE:  {mse:.4f}")
    print(f" > RMSE: {rmse:.4f}")
    print(f" > R2:   {r2:.5f}")
    print("-" * 40)

reporte_meta_5_1("Adamax", theta_adamax, X_test, y_test_raw)
reporte_meta_5_1("Lion", theta_lion, X_test, y_test_raw)