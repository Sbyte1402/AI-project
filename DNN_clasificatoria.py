import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import RobustScaler, OneHotEncoder
from sklearn.metrics import accuracy_score, confusion_matrix, log_loss, classification_report

# ==========================================
# 1. CLASES DE LA RED NEURONAL (CAPAS & ACTIVACIÓN)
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

class Activation_Softmax:
    def forward(self, inputs):
        exp_values = np.exp(inputs - np.max(inputs, axis=1, keepdims=True))
        self.output = exp_values / np.sum(exp_values, axis=1, keepdims=True)
    def backward(self, dvalues):
        self.dinputs = dvalues.copy()

class Loss_CategoricalCrossentropy:
    def forward(self, y_pred, y_true):
        samples = len(y_pred)
        y_pred_clipped = np.clip(y_pred, 1e-7, 1 - 1e-7)
        if len(y_true.shape) == 1:
            correct_confidences = y_pred_clipped[range(samples), y_true]
        elif len(y_true.shape) == 2:
            correct_confidences = np.sum(y_pred_clipped * y_true, axis=1)
        negative_log_likelihoods = -np.log(correct_confidences)
        return np.mean(negative_log_likelihoods)

    def backward(self, dvalues, y_true):
        samples = len(dvalues)
        self.dinputs = dvalues.copy()
        if len(y_true.shape) == 2:
            self.dinputs = self.dinputs - y_true
        else:
            self.dinputs[range(samples), y_true] -= 1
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
# 3. GESTIÓN DE DATOS Y REPORTES
# ==========================================

def get_minibatches(X, y, batch_size):
    m = X.shape[0]
    indices = np.arange(m)
    np.random.shuffle(indices)
    for start in range(0, m, batch_size):
        end = min(start + batch_size, m)
        ix = indices[start:end]
        yield X[ix], y[ix]

def imprimir_arquitectura_actual(dataset_name, n_inputs, n_outputs):
    """Imprime la tabla de arquitectura solo para el dataset actual."""
    print(f"\n\n{'='*60}")
    print(f"         *Arquitectura ({dataset_name}) {n_inputs}-16-16-{n_outputs}")
    print(f"{'-'*60}")
    print(f" {'Capa':<5}\t{'Function de activation':<22}\t{'Dropout'}")
    print(f"   1\t\tSwish\t\t\t  0.0")
    print(f"   2\t\tSwish\t\t\t  0.0")
    print(f"   3\t\tSoftmax\t\t\t  -")
    print("\n")
    
    print(f"            Pre-procesamiento de datos")
    print(f"{'-'*60}")
    print(f"{'Normalización':<15}\t{'tasa entrenamiento':<18}\t{'tasa prueba'}")
    print(f"RobustScaler+\t\t60%\t\t\t     40%")
    print(f"{'-'*60}\n")

def cargar_datos(dataset_name):
    try:
        if dataset_name == "Dermatology":
            df = pd.read_csv('dermatology.dat', header=None, na_values='?', sep='\s+|,', engine='python')
            df = df.fillna(df.mean())
            X = df.iloc[:, :-1].values
            Y = df.iloc[:, -1].values
            Y = Y - 1 
            return X, Y
        elif dataset_name == "Cancer":
            df = pd.read_csv('cancer_dataset.dat', header=None)
            X = df.iloc[:, :-1].values
            Y = df.iloc[:, -1].values
            if isinstance(Y[0], str): Y = np.where(Y == 'M', 1, 0)
            return X, Y
    except FileNotFoundError:
        print(f"ERROR: No se encontró el archivo para {dataset_name}.")
        return None, None

# ==========================================
# 4. ENTRENAMIENTO & EVALUACIÓN (CON GRÁFICAS)
# ==========================================

def train_network(optimizer, X, y, epochs, batch_size):
    n_inputs, n_outputs = X.shape[1], y.shape[1]
    
    # Arquitectura: 16 (Swish) -> 16 (Swish) -> Softmax
    dense1 = Layer_Dense(n_inputs, 16, weight_regularizer_l2=1e-4)
    act1 = Activation_Swish()
    drop1 = Layer_Dropout(rate=0.0)
    
    dense2 = Layer_Dense(16, 16, weight_regularizer_l2=1e-4)
    act2 = Activation_Swish()
    drop2 = Layer_Dropout(rate=0.0)
    
    dense3 = Layer_Dense(16, n_outputs)
    loss_act = Activation_Softmax()
    loss_fn = Loss_CategoricalCrossentropy()
    
    for epoch in range(1, epochs + 1):
        for X_batch, y_batch in get_minibatches(X, y, batch_size):
            # Forward
            dense1.forward(X_batch); act1.forward(dense1.output); drop1.forward(act1.output)
            dense2.forward(drop1.output); act2.forward(dense2.output); drop2.forward(act2.output)
            dense3.forward(drop2.output); loss_act.forward(dense3.output)
            
            # Loss & Backward
            loss_fn.forward(loss_act.output, y_batch)
            loss_fn.backward(loss_act.output, y_batch)
            dense3.backward(loss_fn.dinputs)
            
            drop2.backward(dense3.dinputs); act2.backward(drop2.dinputs); dense2.backward(act2.dinputs)
            drop1.backward(dense2.dinputs); act1.backward(drop1.dinputs); dense1.backward(act1.dinputs)
            
            # Update
            optimizer.pre_update_params()
            optimizer.update_params(dense1); optimizer.update_params(dense2); optimizer.update_params(dense3)
            optimizer.post_update_params()
            
    return [dense1, act1, drop1, dense2, act2, drop2, dense3, loss_act]

def predict(network, X):
    d1, a1, dp1, d2, a2, dp2, d3, sm = network
    d1.forward(X); a1.forward(d1.output); dp1.forward(a1.output, training=False)
    d2.forward(dp1.output); a2.forward(d2.output); dp2.forward(a2.output, training=False)
    d3.forward(dp2.output); sm.forward(d3.output)
    return sm.output

def evaluar_modelo(nombre, network, X_test, y_test_real):
    # Predicción
    y_probs = predict(network, X_test)
    y_pred = np.argmax(y_probs, axis=1)
    
    # Métricas Numéricas
    acc = accuracy_score(y_test_real, y_pred)
    loss = log_loss(y_test_real, y_probs, labels=np.unique(y_test_real))
    cm = confusion_matrix(y_test_real, y_pred)
    report = classification_report(y_test_real, y_pred)
    
    # 1. Imprimir Reporte de Texto
    print(f"\nResultados: {nombre.upper()}")
    print("-" * 50)
    print(f"Accuracy:      {acc:.4f}")
    print(f"Cross Entropy: {loss:.4f}")
    print("-" * 50)
    print("Matriz de Confusión (Numérica):")
    print(cm)
    print("\nReporte de Clasificación:")
    print(report)
    print("-" * 50)
    
    # 2. Desplegar Gráfica Heatmap
    plt.figure(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', cbar=False)
    plt.title(f'Matriz de Confusión - {nombre}\nAcc: {acc:.2%}')
    plt.ylabel('Etiqueta Real')
    plt.xlabel('Predicción')
    plt.tight_layout()
    plt.show()

# ==========================================
# 5. EJECUCIÓN PRINCIPAL
# ==========================================

DATASETS_TO_RUN = ["Dermatology", "Cancer"]
BATCH_SIZE = 32
EPOCHS = 1000

for ds_name in DATASETS_TO_RUN:
    # 1. Cargar Datos
    X_raw, Y_raw = cargar_datos(ds_name)
    if X_raw is None: continue
    
    # 2. Split
    X_train_raw, X_test_raw, y_train_labels, y_test_labels = train_test_split(
        X_raw, Y_raw, test_size=0.40, random_state=42, stratify=Y_raw
    )
    
    # 3. Preprocesamiento
    scaler = RobustScaler()
    X_train = scaler.fit_transform(X_train_raw)
    X_test = scaler.transform(X_test_raw)
    
    encoder = OneHotEncoder(sparse_output=False, categories='auto')
    y_train_onehot = encoder.fit_transform(y_train_labels.reshape(-1, 1))
    
    # 4. IMPRIMIR ARQUITECTURA (Solo del dataset actual)
    n_inputs = X_train.shape[1]
    n_outputs = y_train_onehot.shape[1]
    imprimir_arquitectura_actual(ds_name, n_inputs, n_outputs)
    
    print(f"Iniciando entrenamiento para {ds_name}...")
    
    # 5. Entrenar y Evaluar ADAMAX
    opt_adamax = Optimizer_Adamax(learning_rate=0.005)
    model_adamax = train_network(opt_adamax, X_train, y_train_onehot, EPOCHS, BATCH_SIZE)
    evaluar_modelo("ADAMAX (Mini-batch)", model_adamax, X_test, y_test_labels)
    
    # 6. Entrenar y Evaluar LION
    opt_lion = Optimizer_Lion(learning_rate=0.0005)
    model_lion = train_network(opt_lion, X_train, y_train_onehot, EPOCHS, BATCH_SIZE)
    evaluar_modelo("LION (Mini-batch)", model_lion, X_test, y_test_labels)