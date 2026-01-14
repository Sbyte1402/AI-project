import numpy as np
import pandas as pd
import scipy.io
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import RobustScaler, StandardScaler
from sklearn.metrics import r2_score, mean_squared_error

# ==========================================
# 1. CLASES DE LA RED NEURONAL
# ==========================================

class Layer_Dense:
    def __init__(self, n_inputs, n_neurons, weight_regularizer_l2=0, bias_regularizer_l2=0):
        # Inicialización He
        self.weights = 0.1 * np.random.randn(n_inputs, n_neurons)
        self.biases = np.zeros((1, n_neurons))
        self.weight_regularizer_l2 = weight_regularizer_l2
        self.bias_regularizer_l2 = bias_regularizer_l2

    def forward(self, inputs):
        self.inputs = inputs
        self.output = np.dot(inputs, self.weights) + self.biases

    def backward(self, dvalues):
        self.dweights = np.dot(self.inputs.T, dvalues)
        self.dbiases = np.sum(dvalues, axis=0, keepdims=True)
        # Regularización L2
        if self.weight_regularizer_l2 > 0:
            self.dweights += 2 * self.weight_regularizer_l2 * self.weights
        if self.bias_regularizer_l2 > 0:
            self.dbiases += 2 * self.bias_regularizer_l2 * self.biases
        self.dinputs = np.dot(dvalues, self.weights.T)

class Layer_Dropout:
    def __init__(self, rate):
        self.rate = 1 - rate
        self.binary_mask = None

    def forward(self, inputs, training=True):
        self.inputs = inputs
        if not training:
            self.output = inputs.copy()
            return
        self.binary_mask = np.random.binomial(1, self.rate, size=inputs.shape) / self.rate
        self.output = inputs * self.binary_mask

    def backward(self, dvalues):
        self.dinputs = dvalues * self.binary_mask

class Activation_Swish:
    def forward(self, inputs):
        self.inputs = inputs
        self.output = inputs * (1 / (1 + np.exp(-inputs)))
    def backward(self, dvalues):
        sigmoid = 1 / (1 + np.exp(-self.inputs))
        self.dinputs = dvalues * (self.output + sigmoid * (1 - self.output))

class Activation_Linear:
    def forward(self, inputs):
        self.inputs = inputs
        self.output = inputs
    def backward(self, dvalues):
        self.dinputs = dvalues.copy()

class Loss_MeanSquaredError:
    def calculate(self, output, y):
        sample_losses = np.mean((y - output)**2, axis=-1)
        return np.mean(sample_losses)
    def backward(self, dvalues, y_true):
        samples = len(dvalues)
        outputs = len(dvalues[0])
        self.dinputs = -2 * (y_true - dvalues) / outputs
        self.dinputs = self.dinputs / samples

# ==========================================
# 2. OPTIMIZADORES (MINI-BATCH)
# ==========================================

class Optimizer_Adamax:
    def __init__(self, learning_rate=0.002, beta_1=0.9, beta_2=0.999, epsilon=1e-7):
        self.learning_rate = learning_rate
        self.beta_1 = beta_1
        self.beta_2 = beta_2
        self.epsilon = epsilon
        self.iterations = 0

    def pre_update_params(self): pass

    def update_params(self, layer):
        if not hasattr(layer, 'weight_cache'):
            layer.weight_moment = np.zeros_like(layer.weights)
            layer.weight_cache = np.zeros_like(layer.weights)
            layer.bias_moment = np.zeros_like(layer.biases)
            layer.bias_cache = np.zeros_like(layer.biases)

        layer.weight_moment = self.beta_1 * layer.weight_moment + (1 - self.beta_1) * layer.dweights
        layer.bias_moment = self.beta_1 * layer.bias_moment + (1 - self.beta_1) * layer.dbiases
        layer.weight_cache = np.maximum(self.beta_2 * layer.weight_cache, np.abs(layer.dweights))
        layer.bias_cache = np.maximum(self.beta_2 * layer.bias_cache, np.abs(layer.dbiases))

        step_size = self.learning_rate / (1 - self.beta_1**(self.iterations + 1))
        layer.weights -= step_size * layer.weight_moment / (layer.weight_cache + self.epsilon)
        layer.biases -= step_size * layer.bias_moment / (layer.bias_cache + self.epsilon)

    def post_update_params(self): self.iterations += 1

class Optimizer_Lion:
    def __init__(self, learning_rate=0.0001, beta_1=0.9, beta_2=0.99):
        self.learning_rate = learning_rate
        self.beta_1 = beta_1
        self.beta_2 = beta_2
        self.iterations = 0

    def pre_update_params(self): pass

    def update_params(self, layer):
        if not hasattr(layer, 'lion_momentum_w'):
            layer.lion_momentum_w = np.zeros_like(layer.weights)
            layer.lion_momentum_b = np.zeros_like(layer.biases)

        update_w = self.beta_1 * layer.lion_momentum_w + (1 - self.beta_1) * layer.dweights
        update_b = self.beta_1 * layer.lion_momentum_b + (1 - self.beta_1) * layer.dbiases
        
        layer.weights -= self.learning_rate * np.sign(update_w)
        layer.biases -= self.learning_rate * np.sign(update_b)

        layer.lion_momentum_w = self.beta_2 * layer.lion_momentum_w + (1 - self.beta_2) * layer.dweights
        layer.lion_momentum_b = self.beta_2 * layer.lion_momentum_b + (1 - self.beta_2) * layer.dbiases

    def post_update_params(self): self.iterations += 1

# ==========================================
# 3. GESTIÓN DE DATOS Y REPORTE
# ==========================================

def get_minibatches(X, y, batch_size):
    m = X.shape[0]
    indices = np.arange(m)
    np.random.shuffle(indices)
    for start in range(0, m, batch_size):
        end = min(start + batch_size, m)
        ix = indices[start:end]
        yield X[ix], y[ix]

def imprimir_tablas_arquitectura(dataset_name, n_inputs, n_outputs):
    # Tabla de Arquitectura
    print(f"\n\n{'='*50}")
    print(f"         *Arquitectura ({dataset_name}) {n_inputs}-10-5-{n_outputs}")
    print(f"{'-'*40}")
    print(f" {'Capa':<5}\t{'Function de activation':<22}\t{'Dropout'}")
    print(f"   1\t\tSwish\t\t\t  0.0")
    print(f"   2\t\tSwish\t\t\t  0.0")
    print(f"   3\t\tLinear\t\t\t")
    print("\n")
    
    # Tabla de Pre-procesamiento
    print(f"            Pre-procesamiento de datos")
    print(f"{'-'*60}")
    print(f"{'Normalización':<15}\t{'tasa entrenamiento':<18}\t{'tasa prueba'}")
    print(f"RobustScaler+\t\t60%\t\t\t     40%")
    print(f"{'-'*60}\n")

def cargar_datos(dataset_name):
    try:
        if dataset_name == "ENB2012":
            df = pd.read_excel('ENB2012_data.xlsx')
            X = df.iloc[:, :8].values
            Y = df.iloc[:, 8:10].values
            return X, Y
        elif dataset_name == "Engine":
            mat_data = scipy.io.loadmat('engine_dataset.mat')
            keys = [k for k in mat_data.keys() if not k.startswith('_')]
            X = mat_data[keys[0]]
            Y = mat_data[keys[1]]
            if X.shape[0] < X.shape[1]: X = X.T
            if Y.shape[0] < Y.shape[1]: Y = Y.T
            return X, Y
    except FileNotFoundError:
        print(f"ERROR: No se encontró el archivo para {dataset_name}.")
        return None, None

# ==========================================
# 4. LOOP DE ENTRENAMIENTO
# ==========================================

def train_network(optimizer, X, y, epochs, batch_size):
    n_inputs, n_outputs = X.shape[1], y.shape[1]
    
    # Construcción de la Red según arquitectura 2-10-5-2 (adaptada a inputs)
    dense1 = Layer_Dense(n_inputs, 10, weight_regularizer_l2=1e-4)
    act1 = Activation_Swish()
    drop1 = Layer_Dropout(rate=0.0)
    
    dense2 = Layer_Dense(10, 5, weight_regularizer_l2=1e-4)
    act2 = Activation_Swish()
    drop2 = Layer_Dropout(rate=0.0)
    
    dense3 = Layer_Dense(5, n_outputs)
    act3 = Activation_Linear()
    
    loss_fn = Loss_MeanSquaredError()
    
    for epoch in range(1, epochs + 1):
        for X_batch, y_batch in get_minibatches(X, y, batch_size):
            # Forward
            dense1.forward(X_batch); act1.forward(dense1.output); drop1.forward(act1.output)
            dense2.forward(drop1.output); act2.forward(dense2.output); drop2.forward(act2.output)
            dense3.forward(drop2.output); act3.forward(dense3.output)
            
            # Loss & Backward
            loss_fn.calculate(act3.output, y_batch)
            loss_fn.backward(act3.output, y_batch)
            
            act3.backward(loss_fn.dinputs); dense3.backward(act3.dinputs)
            drop2.backward(dense3.dinputs); act2.backward(drop2.dinputs); dense2.backward(act2.dinputs)
            drop1.backward(dense2.dinputs); act1.backward(drop1.dinputs); dense1.backward(act1.dinputs)
            
            # Update
            optimizer.pre_update_params()
            optimizer.update_params(dense1); optimizer.update_params(dense2); optimizer.update_params(dense3)
            optimizer.post_update_params()
            
    return [dense1, act1, drop1, dense2, act2, drop2, dense3, act3]

def predict(network, X):
    d1, a1, dp1, d2, a2, dp2, d3, a3 = network
    # Training=False para desactivar dropout en predicción
    d1.forward(X); a1.forward(d1.output); dp1.forward(a1.output, training=False)
    d2.forward(dp1.output); a2.forward(d2.output); dp2.forward(a2.output, training=False)
    d3.forward(dp2.output); a3.forward(d3.output)
    return a3.output

def evaluar_modelo(nombre, network, X_test, y_test_real, scaler_y):
    y_pred_scaled = predict(network, X_test)
    y_pred = scaler_y.inverse_transform(y_pred_scaled)
    
    sse = np.sum((y_test_real - y_pred)**2)
    mse = mean_squared_error(y_test_real, y_pred)
    rmse = np.sqrt(mse)
    r2 = r2_score(y_test_real, y_pred)
    
    print(f"\n   -> Resultados {nombre}:")
    print(f"      SSE:  {sse:.4f}")
    print(f"      MSE:  {mse:.4f}")
    print(f"      RMSE: {rmse:.4f}")
    print(f"      R2:   {r2:.5f}")

# ==========================================
# 5. EJECUCIÓN PRINCIPAL (AMBOS DATASETS)
# ==========================================

DATASETS_TO_RUN = ["ENB2012", "Engine"]
BATCH_SIZE = 32
EPOCHS = 2000

for ds_name in DATASETS_TO_RUN:
    # 1. Cargar Datos
    X_raw, Y_raw = cargar_datos(ds_name)
    if X_raw is None: continue
    
    # 2. Imprimir Arquitectura
    imprimir_tablas_arquitectura(ds_name, X_raw.shape[1], Y_raw.shape[1])
    
    # 3. Preprocesamiento
    X_train_raw, X_test_raw, y_train_raw, y_test_raw = train_test_split(X_raw, Y_raw, test_size=0.40, random_state=42)
    
    scaler_x = RobustScaler()
    X_train = scaler_x.fit_transform(X_train_raw)
    X_test = scaler_x.transform(X_test_raw)
    
    scaler_y = StandardScaler()
    y_train = scaler_y.fit_transform(y_train_raw)
    
    print(f"Iniciando entrenamiento para {ds_name}...")
    
    # 4. Entrenar y Evaluar Adamax
    opt_adamax = Optimizer_Adamax(learning_rate=0.005)
    model_adamax = train_network(opt_adamax, X_train, y_train, EPOCHS, BATCH_SIZE)
    evaluar_modelo("ADAMAX (Mini-batch)", model_adamax, X_test, y_test_raw, scaler_y)
    
    # 5. Entrenar y Evaluar Lion
    opt_lion = Optimizer_Lion(learning_rate=0.0005)
    model_lion = train_network(opt_lion, X_train, y_train, EPOCHS, BATCH_SIZE)
    evaluar_modelo("LION (Mini-batch)", model_lion, X_test, y_test_raw, scaler_y)