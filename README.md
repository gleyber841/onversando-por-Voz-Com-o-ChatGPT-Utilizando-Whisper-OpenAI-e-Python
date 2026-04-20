# Conversando-por-Voz-Com-o-ChatGPT-Utilizando-Whisper-OpenAI-e-Python
Conversando por Voz Com o ChatGPT Utilizando Whisper (OpenAI) e Python

#CONVERSANDO POR VOZ

1 - 

import os
from IPython.display import Audio, display, Javascript
from google.colab import output
from base64 import b64decode

# JavaScript para capturar o stream do microfone
RECORD_JS = """
const sleep = time => new Promise(resolve => setTimeout(resolve, time))
const b2text = blob => new Promise(resolve => {
  const reader = new FileReader()
  reader.onloadend = e => resolve(e.srcElement.result)
  reader.readAsDataURL(blob)
})
var record = time => new Promise(async resolve => {
  stream = await navigator.mediaDevices.getUserMedia({ audio: true })
  recorder = new MediaRecorder(stream)
  chunks = []
  recorder.ondataavailable = e => chunks.push(e.data)
  recorder.start()
  await sleep(time)
  recorder.onstop = async ()=>{
    blob = new Blob(chunks)
    text = await b2text(blob)
    resolve(text)
  }
  recorder.stop()
})
"""

def record_audio(sec=5, filename='request_audio.wav'):
    print(f"🎤 Ouvindo por {sec} segundos...")
    display(Javascript(RECORD_JS))
    js_result = output.eval_js(f'record({sec * 1000})')
    audio_bytes = b64decode(js_result.split(',')[1])
    
    with open(filename, 'wb') as f:
        f.write(audio_bytes)
    return filename

# Execução
audio_path = record_audio(sec=5)

2 - Transcrição com OpenAI Whisper

# Instalação da biblioteca
!pip install git+https://github.com/openai/whisper.git -q

import whisper

# Carregando o modelo (o modelo 'small' é um ótimo equilíbrio entre velocidade e precisão)
model = whisper.load_model("small")
result = model.transcribe(audio_path, fp16=False, language='pt')
user_text = result["text"]

print(f"💬 Você disse: {user_text}")

3 - Inteligência Artificial com ChatGPT

!pip install openai -q
import openai

# Configure sua chave de API
os.environ['OPENAI_API_KEY'] = 'SUA_CHAVE_AQUI'
openai.api_key = os.getenv('OPENAI_API_KEY')

def get_chatgpt_response(text):
    response = openai.ChatCompletion.create(
        model="gpt-4o", # Ou "gpt-3.5-turbo"
        messages=[{"role": "user", "content": text}]
    )
    return response.choices[0].message.content

ai_response = get_chatgpt_response(user_text)
print(f"🤖 ChatGPT: {ai_response}")

4 - Resposta em Voz (Text-to-Speech)

from gtts import gTTS

def speak_response(text, lang='pt'):
    tts = gTTS(text=text, lang=lang, slow=False)
    filename = "response_audio.wav"
    tts.save(filename)
    display(Audio(filename, autoplay=True))

speak_response(ai_response)
