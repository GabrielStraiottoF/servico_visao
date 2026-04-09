import os
from datetime import datetime

import streamlit as st
from dotenv import load_dotenv
from PIL import Image

from azure.core.credentials import AzureKeyCredential
from azure.ai.vision.imageanalysis import ImageAnalysisClient
from azure.ai.vision.imageanalysis.models import VisualFeatures

load_dotenv()

AZURE_VISION_ENDPOINT = os.getenv("AZURE_VISION_ENDPOINT")
AZURE_VISION_KEY = os.getenv("AZURE_VISION_KEY")

OUTPUT_DIR = "saidas"
os.makedirs(OUTPUT_DIR, exist_ok=True)

if "uploader_key" not in st.session_state:
    st.session_state.uploader_key = 0

if "texto_extraido" not in st.session_state:
    st.session_state.texto_extraido = ""

if "caminho_salvo" not in st.session_state:
    st.session_state.caminho_salvo = ""

def validar_configuracao() -> tuple[bool, str]:
    if not AZURE_VISION_ENDPOINT:
        return False, "A variável AZURE_VISION_ENDPOINT não foi encontrada no arquivo .env."
    if not AZURE_VISION_KEY:
        return False, "A variável AZURE_VISION_KEY não foi encontrada no arquivo .env."
    return True, ""


def criar_cliente() -> ImageAnalysisClient:
    return ImageAnalysisClient(
        endpoint=AZURE_VISION_ENDPOINT,
        credential=AzureKeyCredential(AZURE_VISION_KEY)
    )


def extrair_texto_ocr(image_bytes: bytes) -> str:
    client = criar_cliente()

    result = client.analyze(
        image_data=image_bytes,
        visual_features=[VisualFeatures.READ]
    )

    linhas_extraidas = []

    if result.read is not None and result.read.blocks:
        for block in result.read.blocks:
            if block.lines:
                for line in block.lines:
                    if line.text:
                        linhas_extraidas.append(line.text)

    return "\n".join(linhas_extraidas).strip()


def salvar_texto_em_arquivo(texto: str, nome_base: str) -> str:
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    nome_limpo = os.path.splitext(nome_base)[0].replace(" ", "_")
    caminho_arquivo = os.path.join(OUTPUT_DIR, f"{nome_limpo}_{timestamp}.txt")

    with open(caminho_arquivo, "w", encoding="utf-8") as arquivo:
        arquivo.write(texto)

    return caminho_arquivo


def limpar_tela():
    st.session_state.texto_extraido = ""
    st.session_state.caminho_salvo = ""
    st.session_state.uploader_key += 1
    st.rerun()


def exibir_instrucoes():
    with st.expander("Como usar", expanded=False):
        st.markdown(
            """
            1. Faça upload de uma imagem com texto
            2. Clique em **Executar OCR**
            3. Visualize o texto extraído
            4. Baixe o arquivo `.txt` gerado

            **Formatos aceitos:** PNG, JPG, JPEG, BMP, TIFF, WEBP
            """
        )
st.set_page_config(
    page_title="Leitor de Documentos com OCR",
    page_icon="📄",
    layout="centered"
)

st.title("📄 Leitor de Documentos com Azure AI Vision")
st.write("Faça upload de uma imagem, extraia o texto com OCR e salve o resultado em arquivo `.txt`.")

exibir_instrucoes()

ok, mensagem = validar_configuracao()
if not ok:
    st.error(mensagem)
    st.info(
        "Crie um arquivo `.env` na raiz do projeto com:\n\n"
        "AZURE_VISION_ENDPOINT=seu_endpoint\n"
        "AZURE_VISION_KEY=sua_chave"
    )
    st.stop()

arquivo = st.file_uploader(
    "Selecione uma imagem",
    type=["png", "jpg", "jpeg", "bmp", "tiff", "webp"],
    key=f"uploader_{st.session_state.uploader_key}"
)

if arquivo is not None:
    st.subheader("Pré-visualização")

    try:
        image = Image.open(arquivo)
        st.image(image, caption="Imagem enviada", width="stretch")
    except Exception:
        st.warning("Não foi possível exibir a prévia da imagem, mas o arquivo ainda pode ser processado.")

    col1, col2 = st.columns(2)

    with col1:
        executar = st.button("Executar OCR", width="stretch")

    with col2:
        limpar = st.button("Limpar tela", width="stretch")

    if limpar:
        limpar_tela()

    if executar:
        try:
            with st.spinner("Extraindo texto da imagem..."):
                image_bytes = arquivo.getvalue()
                texto = extrair_texto_ocr(image_bytes)

            st.session_state.texto_extraido = texto

            if texto:
                caminho = salvar_texto_em_arquivo(texto, arquivo.name)
                st.session_state.caminho_salvo = caminho
            else:
                st.session_state.caminho_salvo = ""

        except Exception as e:
            st.error(f"Erro ao processar OCR: {e}")

if st.session_state.texto_extraido:
    st.success("Texto extraído com sucesso!")

    st.subheader("Texto encontrado")
    st.text_area("Resultado do OCR", st.session_state.texto_extraido, height=300)

    if st.session_state.caminho_salvo:
        st.info(f"Arquivo salvo em: {st.session_state.caminho_salvo}")

        with open(st.session_state.caminho_salvo, "rb") as f:
            st.download_button(
                label="📥 Baixar arquivo .txt",
                data=f.read(),
                file_name=os.path.basename(st.session_state.caminho_salvo),
                mime="text/plain",
                width="stretch",
                on_click="ignore"
            )

elif arquivo is not None:
    if st.session_state.texto_extraido == "":
        pass