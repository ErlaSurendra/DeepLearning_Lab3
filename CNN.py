#!/usr/bin/env python3

import time
import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt
from tensorflow.keras import datasets


# Config / Hyperparameters

tf.random.set_seed(42)
np.random.seed(42)

BATCH_SIZE = 128
VAL_BATCH = 256
EPOCHS = 3         # increase for better comparisons
LR = 1e-3
EPS = 1e-5
AUTOTUNE = tf.data.AUTOTUNE


# Data

(x_train, y_train), (x_test, y_test) = datasets.fashion_mnist.load_data()

# Cast labels to int32 (required by SparseCategoricalCrossentropy)
y_train = y_train.astype("int32")
y_test  = y_test.astype("int32")

# Normalize & expand dims
x_train = (x_train.astype("float32") / 255.0)[..., None]
x_test  = (x_test.astype("float32") / 255.0)[..., None]

# Validation split
val_size = 6000
x_val = x_train[-val_size:]
y_val = y_train[-val_size:]
x_train = x_train[:-val_size]
y_train = y_train[:-val_size]

# tf.data pipeline
def make_dataset(x, y, batch, shuffle=False):
    ds = tf.data.Dataset.from_tensor_slices((x, y))
    ds = ds.map(lambda a,b: (tf.cast(a, tf.float32), tf.cast(b, tf.int32)), num_parallel_calls=AUTOTUNE)
    if shuffle:
        ds = ds.shuffle(10000)
    ds = ds.batch(batch, drop_remainder=False).cache().prefetch(AUTOTUNE)
    return ds

train_ds = make_dataset(x_train, y_train, BATCH_SIZE, shuffle=True)
val_ds   = make_dataset(x_val,   y_val,   VAL_BATCH, shuffle=False)
test_ds  = make_dataset(x_test,  y_test,  VAL_BATCH, shuffle=False)


# Helper: make CNN variables (low-level TF ops)

def make_cnn_vars(name_prefix):
    return {
        'conv1_w': tf.Variable(tf.random.normal([3,3,1,32]) * 0.1, name=name_prefix+'_conv1_w'),
        'conv1_b': tf.Variable(tf.zeros([32]), name=name_prefix+'_conv1_b'),
        'conv2_w': tf.Variable(tf.random.normal([3,3,32,64]) * 0.1, name=name_prefix+'_conv2_w'),
        'conv2_b': tf.Variable(tf.zeros([64]), name=name_prefix+'_conv2_b'),
        'fc_w': tf.Variable(tf.random.normal([7*7*64,128]) * 0.1, name=name_prefix+'_fc_w'),
        'fc_b': tf.Variable(tf.zeros([128]), name=name_prefix+'_fc_b'),
        'out_w': tf.Variable(tf.random.normal([128,10]) * 0.1, name=name_prefix+'_out_w'),
        'out_b': tf.Variable(tf.zeros([10]), name=name_prefix+'_out_b'),
    }


# Custom Normalization Implementations

def batch_norm_custom(x, gamma, beta):
    mean = tf.reduce_mean(x, axis=[0,1,2], keepdims=True)
    var  = tf.reduce_mean(tf.square(x - mean), axis=[0,1,2], keepdims=True)
    x_hat = (x - mean) / tf.sqrt(var + EPS)
    return gamma * x_hat + beta

def layer_norm_custom(x, gamma, beta):
    mean = tf.reduce_mean(x, axis=[1,2,3], keepdims=True)
    var  = tf.reduce_mean(tf.square(x - mean), axis=[1,2,3], keepdims=True)
    x_hat = (x - mean) / tf.sqrt(var + EPS)
    return gamma * x_hat + beta

def weight_norm_custom(v, g):
    v_shape = tf.shape(v)
    v_flat = tf.reshape(v, [-1, v_shape[-1]])
    v_norm = tf.sqrt(tf.reduce_sum(tf.square(v_flat), axis=0, keepdims=True) + EPS)  # [1, out]
    g_reshaped = tf.reshape(g, [1, -1])  # [1, out]
    coeff = g_reshaped / v_norm        # [1, out]
    coeff_reshaped = tf.reshape(coeff, [1,1,1,-1])
    w = coeff_reshaped * v
    return w


# Low-level CNN forward using custom norms

def conv_block(x, kernel, bias, norm_type, norm_vars, training=True):
    x = tf.nn.conv2d(x, kernel, strides=1, padding='SAME') + bias
    if norm_type == 'batch':
        gamma = norm_vars['gamma']; beta = norm_vars['beta']
        x = batch_norm_custom(x, gamma, beta)
    elif norm_type == 'layer':
        gamma = norm_vars['gamma']; beta = norm_vars['beta']
        x = layer_norm_custom(x, gamma, beta)
    return tf.nn.relu(x)

def forward_pass(params, norm_config, x, training=True):
    # conv1
    w1 = params['conv1_w']; b1 = params['conv1_b']
    if norm_config.get('conv1') == 'weight':
        w1 = weight_norm_custom(params['conv1_v'], params['conv1_g'])
    x1 = conv_block(x, w1, b1, norm_config.get('conv1','none'), params.get('conv1_norm', {}), training=training)
    x1 = tf.nn.max_pool2d(x1, ksize=2, strides=2, padding='SAME')
    # conv2
    w2 = params['conv2_w']; b2 = params['conv2_b']
    if norm_config.get('conv2') == 'weight':
        w2 = weight_norm_custom(params['conv2_v'], params['conv2_g'])
    x2 = conv_block(x1, w2, b2, norm_config.get('conv2','none'), params.get('conv2_norm', {}), training=training)
    x2 = tf.nn.max_pool2d(x2, ksize=2, strides=2, padding='SAME')
    flat = tf.reshape(x2, [tf.shape(x2)[0], -1])
    fc = tf.matmul(flat, params['fc_w']) + params['fc_b']
    fc = tf.nn.relu(fc)
    logits = tf.matmul(fc, params['out_w']) + params['out_b']
    return logits


# Norm var maker (gamma/beta) using safe names (underscores)

def make_norm_vars(channels, prefix):
    return {'gamma': tf.Variable(tf.ones([1,1,1,channels]), name=prefix+'_gamma'),
            'beta':  tf.Variable(tf.zeros([1,1,1,channels]), name=prefix+'_beta')}


# Parameter builder

def build_params(base_name, use_weightnorm=False, use_batchnorm=False, use_layernorm=False):
    p = make_cnn_vars(base_name)
    if use_weightnorm:
        p['conv1_v'] = tf.Variable(p['conv1_w'].numpy(), name=base_name+'_conv1_v')
        p['conv1_g'] = tf.Variable(tf.ones([p['conv1_w'].shape[-1]], dtype=tf.float32), name=base_name+'_conv1_g')
        p['conv2_v'] = tf.Variable(p['conv2_w'].numpy(), name=base_name+'_conv2_v')
        p['conv2_g'] = tf.Variable(tf.ones([p['conv2_w'].shape[-1]], dtype=tf.float32), name=base_name+'_conv2_g')
        p['conv1_w'] = p['conv1_v']; p['conv2_w'] = p['conv2_v']
    if use_batchnorm:
        p['conv1_norm'] = make_norm_vars(32, base_name+'_conv1bn')
        p['conv2_norm'] = make_norm_vars(64, base_name+'_conv2bn')
    if use_layernorm:
        p['conv1_norm'] = make_norm_vars(32, base_name+'_conv1ln')
        p['conv2_norm'] = make_norm_vars(64, base_name+'_conv2ln')
    return p


# Loss / metrics

loss_obj = tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True)

def compute_loss_and_acc(params, norm_cfg, x, y, training=True):
    logits = forward_pass(params, norm_cfg, x, training=training)
    loss = loss_obj(y, logits)
    preds = tf.argmax(logits, axis=-1, output_type=tf.int32)
    acc = tf.reduce_mean(tf.cast(tf.equal(preds, y), tf.float32))
    return loss, acc


# Train loop utilities

def get_var_list(params):
    var_list = []
    for k, v in params.items():
        if isinstance(v, dict):
            for sub in v.values():
                var_list.append(sub)
        else:
            var_list.append(v)
    return var_list

def train_model(params, norm_cfg, epochs=3, lr=1e-3, model_name='model'):
    opt = tf.keras.optimizers.Adam(lr)
    var_list = get_var_list(params)
    history = {'train_loss':[], 'train_acc':[], 'val_loss':[], 'val_acc':[]}
    for ep in range(epochs):
        t0 = time.time()
        train_losses = []; train_accs = []
        for xb, yb in train_ds:
            with tf.GradientTape() as tape:
                loss, acc = compute_loss_and_acc(params, norm_cfg, xb, yb, training=True)
            grads = tape.gradient(loss, var_list)
            opt.apply_gradients(zip(grads, var_list))
            train_losses.append(float(loss)); train_accs.append(float(acc))
        val_losses = []; val_accs = []
        for xb, yb in val_ds:
            l,a = compute_loss_and_acc(params, norm_cfg, xb, yb, training=False)
            val_losses.append(float(l)); val_accs.append(float(a))
        history['train_loss'].append(np.mean(train_losses))
        history['train_acc'].append(np.mean(train_accs))
        history['val_loss'].append(np.mean(val_losses))
        history['val_acc'].append(np.mean(val_accs))
        print(f"{model_name} Epoch {ep+1}/{epochs} - train_loss {history['train_loss'][-1]:.4f}, train_acc {history['train_acc'][-1]:.4f}, val_acc {history['val_acc'][-1]:.4f} time:{time.time()-t0:.2f}s")
    return history


# Run experiments (Baseline, Custom BN/LN/WN)

results = {}

# Baseline
params_base = build_params('base', use_weightnorm=False, use_batchnorm=False, use_layernorm=False)
results['baseline'] = train_model(params_base, {}, epochs=EPOCHS, lr=LR, model_name='Baseline_noNorm')

# Custom BatchNorm
params_bn = build_params('custom_bn', use_batchnorm=True)
results['custom_bn'] = train_model(params_bn, {'conv1':'batch','conv2':'batch'}, epochs=EPOCHS, lr=LR, model_name='CustomBatchNorm')

# Custom LayerNorm
params_ln = build_params('custom_ln', use_layernorm=True)
results['custom_ln'] = train_model(params_ln, {'conv1':'layer','conv2':'layer'}, epochs=EPOCHS, lr=LR, model_name='CustomLayerNorm')

# Custom WeightNorm
params_wn = build_params('custom_wn', use_weightnorm=True)
results['custom_wn'] = train_model(params_wn, {'conv1':'weight','conv2':'weight'}, epochs=EPOCHS, lr=LR, model_name='CustomWeightNorm')


# Keras comparison models (uses tf.keras layers directly)

class KerasSmallModel(tf.keras.Model):
    def __init__(self, use_bn=False, use_ln=False):
        super().__init__()
        self.conv1 = tf.keras.layers.Conv2D(32, 3, padding='same', activation=None, name='keras_conv1')
        self.conv2 = tf.keras.layers.Conv2D(64, 3, padding='same', activation=None, name='keras_conv2')
        self.pool = tf.keras.layers.MaxPool2D(2, name='keras_pool')
        self.flatten = tf.keras.layers.Flatten(name='keras_flatten')
        self.fc = tf.keras.layers.Dense(128, activation='relu', name='keras_fc')
        self.out = tf.keras.layers.Dense(10, name='keras_out')
        self.use_bn = use_bn
        self.use_ln = use_ln
        if use_bn:
            self.bn1 = tf.keras.layers.BatchNormalization(name='keras_bn1')
            self.bn2 = tf.keras.layers.BatchNormalization(name='keras_bn2')
        if use_ln:
            self.ln1 = tf.keras.layers.LayerNormalization(axis=[1,2,3], name='keras_ln1')
            self.ln2 = tf.keras.layers.LayerNormalization(axis=[1,2,3], name='keras_ln2')

    def call(self, x, training=False):
        x = self.conv1(x)
        if self.use_bn:
            x = self.bn1(x, training=training)
        if self.use_ln:
            x = self.ln1(x)
        x = tf.nn.relu(x)
        x = self.pool(x)
        x = self.conv2(x)
        if self.use_bn:
            x = self.bn2(x, training=training)
        if self.use_ln:
            x = self.ln2(x)
        x = tf.nn.relu(x)
        x = self.pool(x)
        x = self.flatten(x)
        x = self.fc(x)
        return self.out(x)

def train_keras_model(model, epochs=EPOCHS, lr=LR, name='keras'):
    opt = tf.keras.optimizers.Adam(lr)
    hist = {'train_loss':[], 'train_acc':[], 'val_loss':[], 'val_acc':[]}
    for ep in range(epochs):
        t0 = time.time()
        train_losses=[]; train_accs=[]
        for xb, yb in train_ds:
            with tf.GradientTape() as tape:
                logits = model(xb, training=True)
                loss = loss_obj(yb, logits)
                preds = tf.argmax(logits, axis=-1, output_type=tf.int32)
                acc = tf.reduce_mean(tf.cast(tf.equal(preds, yb), tf.float32))
            grads = tape.gradient(loss, model.trainable_variables)
            opt.apply_gradients(zip(grads, model.trainable_variables))
            train_losses.append(float(loss)); train_accs.append(float(acc))
        val_losses=[]; val_accs=[]
        for xb, yb in val_ds:
            logits = model(xb, training=False)
            l = loss_obj(yb, logits)
            preds = tf.argmax(logits, axis=-1, output_type=tf.int32)
            a = tf.reduce_mean(tf.cast(tf.equal(preds, yb), tf.float32))
            val_losses.append(float(l)); val_accs.append(float(a))
        hist['train_loss'].append(np.mean(train_losses)); hist['train_acc'].append(np.mean(train_accs))
        hist['val_loss'].append(np.mean(val_losses)); hist['val_acc'].append(np.mean(val_accs))
        print(f"{name} Epoch {ep+1}/{epochs} train_acc {hist['train_acc'][-1]:.4f} val_acc {hist['val_acc'][-1]:.4f} time:{time.time()-t0:.2f}s")
    return hist, model

# train Keras BN
keras_bn = KerasSmallModel(use_bn=True)
hist_kbn, _ = train_keras_model(keras_bn, epochs=EPOCHS, lr=LR, name='KerasBatchNorm')
results['keras_bn'] = hist_kbn

# train Keras LN
keras_ln = KerasSmallModel(use_ln=True)
hist_kln, _ = train_keras_model(keras_ln, epochs=EPOCHS, lr=LR, name='KerasLayerNorm')
results['keras_ln'] = hist_kln


# Gradient-norm comparison (single batch)

xb, yb = next(iter(train_ds))

# Custom BN grads
params_for_grad = build_params('grad_bn', use_batchnorm=True)
var_list_custom = get_var_list(params_for_grad)
with tf.GradientTape() as tape:
    logits = forward_pass(params_for_grad, {'conv1':'batch','conv2':'batch'}, xb, training=True)
    loss = loss_obj(yb, logits)
grads_custom = tape.gradient(loss, var_list_custom)

# Keras BN grads
tf_bn_model = KerasSmallModel(use_bn=True)
# warm up / build
_ = tf_bn_model(xb[:8], training=True)
with tf.GradientTape() as tape2:
    logits2 = tf_bn_model(xb[:8], training=True)
    loss2 = loss_obj(yb[:8], logits2)
grads_tf = tape2.gradient(loss2, tf_bn_model.trainable_variables)

def grad_norms(glist, limit=10):
    norms = []
    for g in glist[:limit]:
        if g is None:
            norms.append(np.nan)
        else:
            norms.append(float(tf.norm(g).numpy()))
    return norms

print("Gradient norms (first 10) - custom model:", grad_norms(grads_custom))
print("Gradient norms (first 10) - tf.keras model:", grad_norms(grads_tf))

# ---------------------------
# Plot results
# ---------------------------
for key, h in results.items():
    epochs_range = range(1, len(h['train_acc'])+1)
    plt.figure()
    plt.plot(epochs_range, h['train_acc'], label='train_acc')
    plt.plot(epochs_range, h['val_acc'], label='val_acc')
    plt.title(f"{key} accuracy")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.legend()
    plt.show()

print("Final validation accuracies:")
for k,h in results.items():
    print(f"{k}: val_acc = {h['val_acc'][-1]:.4f}")
