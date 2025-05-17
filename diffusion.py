import tensorflow as tf
import numpy as np
from config import TIMESTEPS

def cosine_beta_schedule(timesteps, s=0.008):
    steps = timesteps + 1
    x = tf.linspace(0.0, timesteps, steps)
    s_const = tf.constant(s, dtype=tf.float32)
    pi_tensor = tf.constant(np.pi, dtype=tf.float32)
    half_pi = pi_tensor * 0.5
    alphas_cumprod = tf.cos(((x / timesteps) + s_const) / (1.0 + s_const) * half_pi) ** 2
    alphas_cumprod = alphas_cumprod / alphas_cumprod[0]
    betas = 1.0 - (alphas_cumprod[1:] / alphas_cumprod[:-1])
    return tf.clip_by_value(betas, 0.0001, 0.9999)

beta = cosine_beta_schedule(TIMESTEPS)
alpha = 1.0 - beta
alpha_bar = tf.math.cumprod(alpha)

def forward_noise(x0, t):
    noise = tf.random.normal(shape=tf.shape(x0))
    sqrt_alpha_bar_t = tf.gather(tf.sqrt(alpha_bar), t)[:, None, None, None]
    sqrt_one_minus_alpha_bar_t = tf.gather(tf.sqrt(1.0 - alpha_bar), t)[:, None, None, None]

    noisy_image = sqrt_alpha_bar_t * x0 + sqrt_one_minus_alpha_bar_t * noise
    return noisy_image, noise