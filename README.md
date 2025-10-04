# 🚪 C3S - AutoAccess  
**Sistema de Controle de Acesso Inteligente (Reconhecimento Facial + OCR de Placas)**  
Desenvolvido pela **C3S**

---

## 🧠 Visão Geral

O **C3S - AutoAccess** é um sistema de controle de entrada automatizado que combina **reconhecimento facial** com **leitura automática de placas veiculares**.  
O acesso é liberado somente quando **o rosto e a placa são reconhecidos como autorizados**, garantindo segurança e rastreabilidade total.

O sistema utiliza:
- 🧩 **DeepFace (modelo SFace)** para reconhecimento facial.  
- 🔍 **EasyOCR** para leitura das placas de veículos.  
- 💾 **SQLite (`controle.db`)** para armazenar autorizações e logs de acessos.

---

## 🖼️ Interface

A interface gráfica foi construída em **PyQt6**, com duas câmeras exibidas lado a lado:

| Câmera | Função | Borda |
|---------|---------|--------|
| Esquerda | Captura e validação facial | 🟢 Verde → rosto aprovado / 🔴 Vermelho → não reconhecido |
| Direita | Leitura de placa veicular | 🟢 Verde → placa válida / 🔴 Vermelho → inválida / 🟡 Aguardando veículo |

Na parte inferior:
- Mensagem de status em tempo real.  
- Botão **🔄 Reset** para reiniciar manualmente o ciclo.  

---

## ⚙️ Fluxo de Operação

1️⃣ **Reconhecimento Facial**  
- O sistema tenta identificar o rosto por até *30 segundos* (configurável).  
- Se o rosto for reconhecido → continua para leitura da placa.  
- Se não for reconhecido → acesso negado.

2️⃣ **Leitura de Placa**  
- OCR tenta identificar a placa por até *10 segundos*.  
- Se encontrada e autorizada → acesso liberado.  
- Caso contrário → acesso negado.

3️⃣ **Registro Automático de Entrada**  
- Apenas acessos **aprovados** são registrados.  
- São salvos:
  - Nome do usuário  
  - Placa do veículo  
  - Fotos (rosto e placa)  
  - Timestamp da entrada  

4️⃣ **Pausa de 30s + Reset Manual**  
- Após uma entrada (ou negação), o sistema pausa automaticamente.  
- O operador pode reiniciar o ciclo clicando em **🔄 Reset**.

---

## 🧾 Estrutura do Banco de Dados (`controle.db`)

### 🔹 Tabela `autorizacoes`  
*(gerenciada pelo `cadastro.py`)*  
Armazena quem está autorizado a entrar:

| Campo | Tipo | Descrição |
|--------|------|-----------|
| id | INTEGER | Identificador único |
| nome | TEXT | Nome da pessoa |
| rosto | TEXT | Caminho da imagem facial cadastrada |
| placa | TEXT | Placa do veículo autorizado |
| validade | DATE | Data de validade do cadastro |

---

### 🔹 Tabela `acessos_liberados`  
*(gerada automaticamente pelo AutoAccess)*  
Registra apenas os acessos efetivamente liberados:

| Campo | Tipo | Descrição |
|--------|------|-----------|
| id | INTEGER | Identificador |
| nome | TEXT | Nome do usuário reconhecido |
| placa | TEXT | Placa do veículo autorizado |
| caminho_rosto | TEXT | Caminho da imagem facial capturada |
| caminho_placa | TEXT | Caminho da imagem da placa capturada |
| timestamp | DATETIME | Momento da entrada |

---

## 🧰 Requisitos

### 📦 Dependências principais
```bash
pip install opencv-python
pip install PyQt6
pip install deepface
pip install easyocr
pip install numpy
pip install tensorflow
