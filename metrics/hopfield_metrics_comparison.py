"""
Análisis de métricas para la Red de Hopfield
Compara el rendimiento con diferente número de patrones (5, 6, 7)
"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import os

def load_patterns_from_folder(folder='paterns'):
    """Carga todos los patrones CSV desde una carpeta."""
    patrones = {}
    for filename in os.listdir(folder):
        if filename.endswith('.csv'):
            letter = filename.replace('.csv', '')
            data = pd.read_csv(os.path.join(folder, filename), header=None)
            matriz = data.values
            matriz = np.where(matriz == 0, -1, matriz)
            patrones[letter] = matriz.flatten()
    return patrones

class HopfieldNetwork:
    def __init__(self, num_neurons):
        self.num_neurons = num_neurons
        self.weights = np.zeros((num_neurons, num_neurons))
        
    def train(self, patterns):
        self.weights = np.zeros((self.num_neurons, self.num_neurons))
        for pattern in patterns:
            pattern = pattern.reshape(-1, 1)
            self.weights += np.dot(pattern, pattern.T)
        np.fill_diagonal(self.weights, 0)
    
    def update(self, pattern, steps=10):
        pattern = pattern.reshape(-1, 1)
        for _ in range(steps):
            activation = np.dot(self.weights, pattern)
            pattern = np.where(activation >= 0, 1, -1)
        return pattern.flatten()
    
    def energy(self, pattern):
        """Calcula la energía de la red para un patrón."""
        pattern = pattern.reshape(-1, 1)
        return -0.5 * np.dot(pattern.T, np.dot(self.weights, pattern))[0, 0]

def aplicar_ruido(patron, porcentaje_ruido):
    """Invierte aleatoriamente un porcentaje de bits del patrón."""
    ruidoso = patron.copy()
    n_cambios = int(len(patron) * porcentaje_ruido / 100)
    indices = np.random.choice(len(patron), n_cambios, replace=False)
    for idx in indices:
        ruidoso[idx] = -ruidoso[idx]
    return ruidoso

def calculate_accuracy(original, reconstructed):
    """Calcula el porcentaje de bits correctos."""
    return np.mean(original == reconstructed) * 100

def calculate_hamming_distance(original, reconstructed):
    """Calcula la distancia de Hamming."""
    return np.sum(original != reconstructed)

def calculate_classification(patterns, reconstructed):
    """
    Clasifica el patrón reconstruido encontrando el patrón almacenado
    más cercano en términos de distancia de Hamming.
    """
    best_match = None
    min_hamming = float('inf')
    for name, pattern in patterns.items():
        hamming = calculate_hamming_distance(pattern, reconstructed)
        if hamming < min_hamming:
            min_hamming = hamming
            best_match = name
    return best_match, min_hamming

def test_network(patterns_dict, num_patterns, noise_levels=[0, 5, 10, 15, 20, 25, 30, 35, 40, 45, 50], num_tests=10):
    """Prueba la red con un número específico de patrones."""
    # Seleccionar los primeros num_patterns
    selected_letters = list(patterns_dict.keys())[:num_patterns]
    patterns = [patterns_dict[letter] for letter in selected_letters]
    
    # Entrenar red
    num_neurons = patterns[0].size
    hopfield = HopfieldNetwork(num_neurons)
    hopfield.train(patterns)
    
    # Crear diccionario de patrones para clasificación
    patterns_for_class = {letter: patterns_dict[letter] for letter in selected_letters}
    
    results = []
    
    for noise in noise_levels:
        bit_acc_sum = 0
        hamming_sum = 0
        conv_steps_sum = 0
        correct_class = 0
        total_tests = num_patterns * num_tests
        
        for letter in selected_letters:
            original = patterns_dict[letter]
            for _ in range(num_tests):
                noisy = aplicar_ruido(original, noise)
                reconstructed = hopfield.update(noisy, steps=10)
                
                bit_acc = calculate_accuracy(original, reconstructed)
                hamming = calculate_hamming_distance(original, reconstructed)
                
                bit_acc_sum += bit_acc
                hamming_sum += hamming
                
                # Clasificación
                best_match, _ = calculate_classification(patterns_for_class, reconstructed)
                if best_match == letter:
                    correct_class += 1
        
        results.append({
            'noise': noise,
            'bit_accuracy': bit_acc_sum / total_tests,
            'hamming_distance': hamming_sum / total_tests,
            'accuracy': (correct_class / total_tests) * 100
        })
    
    return results

def plot_comparison(all_results, output_file='metrics/comparison_patterns.png'):
    """Grafica la comparación de rendimiento para diferentes números de patrones."""
    plt.figure(figsize=(14, 5))
    
    # Colores para diferentes números de patrones
    colors = {5: '#2ecc71', 6: '#3498db', 7: '#e74c3c'}
    labels = {5: '5 Patrones', 6: '6 Patrones', 7: '7 Patrones'}
    
    # Gráfico 1: Bit Accuracy
    plt.subplot(1, 3, 1)
    for num_pat, results in all_results.items():
        noises = [r['noise'] for r in results]
        bit_acc = [r['bit_accuracy'] for r in results]
        plt.plot(noises, bit_acc, 'o-', color=colors[num_pat], label=labels[num_pat], linewidth=2)
    plt.xlabel('Ruido (%)', fontsize=11)
    plt.ylabel('Bit Accuracy (%)', fontsize=11)
    plt.title('Precisión de Bits vs Ruido', fontsize=12)
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.ylim([0, 105])
    
    # Gráfico 2: Hamming Distance
    plt.subplot(1, 3, 2)
    for num_pat, results in all_results.items():
        noises = [r['noise'] for r in results]
        hamming = [r['hamming_distance'] for r in results]
        plt.plot(noises, hamming, 's-', color=colors[num_pat], label=labels[num_pat], linewidth=2)
    plt.xlabel('Ruido (%)', fontsize=11)
    plt.ylabel('Distancia de Hamming', fontsize=11)
    plt.title('Distancia de Hamming vs Ruido', fontsize=12)
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    # Gráfico 3: Classification Accuracy
    plt.subplot(1, 3, 3)
    for num_pat, results in all_results.items():
        noises = [r['noise'] for r in results]
        accuracy = [r['accuracy'] for r in results]
        plt.plot(noises, accuracy, '^-', color=colors[num_pat], label=labels[num_pat], linewidth=2)
    plt.xlabel('Ruido (%)', fontsize=11)
    plt.ylabel('Accuracy (%)', fontsize=11)
    plt.title('Precisión de Clasificación vs Ruido', fontsize=12)
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.ylim([0, 105])
    
    plt.suptitle('Comparación de Rendimiento: Red de Hopfield', fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig(output_file, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Gráfico guardado: {output_file}")

def print_summary(all_results):
    """Imprime un resumen de las métricas."""
    print("=" * 70)
    print("ANÁLISIS COMPARATIVO - RED DE HOPFIELD")
    print("=" * 70)
    
    # Imprimir tabla de métricas para cada configuración
    for num_pat, results in sorted(all_results.items()):
        print(f"\n{'─' * 70}")
        print(f"📊 CONFIGURACIÓN: {num_pat} PATRONES")
        print(f"{'─' * 70}")
        print(f"{'Ruido':>6} | {'Bit Acc':>8} | {'Hamming':>8} | {'Accuracy':>8}")
        print(f"{'─' * 70}")
        for r in results:
            print(f"{r['noise']:>6}% | {r['bit_accuracy']:>7.1f}% | {r['hamming_distance']:>8.1f} | {r['accuracy']:>7.1f}%")
    
    # Resumen de puntos clave
    print("\n" + "=" * 70)
    print("RESUMEN DE RENDIMIENTO")
    print("=" * 70)
    
    for num_pat, results in sorted(all_results.items()):
        # Encontrar punto donde accuracy baja del 50%
        failure_point = None
        for r in results:
            if r['accuracy'] < 50:
                failure_point = r['noise']
                break
        
        # Accuracy a 10% ruido (típico)
        acc_10 = next((r['accuracy'] for r in results if r['noise'] == 10), 0)
        acc_20 = next((r['accuracy'] for r in results if r['noise'] == 20), 0)
        acc_30 = next((r['accuracy'] for r in results if r['noise'] == 30), 0)
        
        print(f"\n{num_pat} Patrones:")
        print(f"  • Accuracy @ 10% ruido: {acc_10:.1f}%")
        print(f"  • Accuracy @ 20% ruido: {acc_20:.1f}%")
        print(f"  • Accuracy @ 30% ruido: {acc_30:.1f}%")
        if failure_point:
            print(f"  • Punto de fallo (<50%): {failure_point}% ruido")
        else:
            print(f"  • Punto de fallo: >50% ruido")

def save_csv_results(all_results):
    """Guarda los resultados en un archivo CSV."""
    all_rows = []
    for num_pat, results in all_results.items():
        for r in results:
            all_rows.append({
                'num_patterns': num_pat,
                'noise': r['noise'],
                'bit_accuracy': r['bit_accuracy'],
                'hamming_distance': r['hamming_distance'],
                'accuracy': r['accuracy']
            })
    
    df = pd.DataFrame(all_rows)
    df.to_csv('metrics/comparison_patterns.csv', index=False)
    print("Resultados CSV guardados: metrics/comparison_patterns.csv")
    return df

if __name__ == "__main__":
    # Crear carpeta metrics si no existe
    if not os.path.exists('metrics'):
        os.makedirs('metrics')
    
    # Cargar patrones desde la carpeta paterns
    print("Cargando patrones desde 'paterns/'...")
    patrones = load_patterns_from_folder('paterns')
    print(f"Patrones disponibles: {list(patrones.keys())}")
    
    # Probar con 5, 6 y 7 patrones
    all_results = {}
    
    for num_pat in [5, 6, 7]:
        print(f"\n🔄 Probando con {num_pat} patrones...")
        results = test_network(patrones, num_pat, num_tests=10)
        all_results[num_pat] = results
    
    # Generar gráficos y resumen
    plot_comparison(all_results)
    print_summary(all_results)
    save_csv_results(all_results)
    
    print("\n✅ Análisis completado!")
