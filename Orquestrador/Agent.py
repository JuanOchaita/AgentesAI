
import os
import json
from typing import List, Dict, Any, Union
from openai import OpenAI
from dotenv import load_dotenv

load_dotenv()

class RestrictedChatGPTAgent:

    def __init__(
        self,
        PromtBase: str,
        DataInput: Union[str, List[str]],
        OBJETIVO: str,
        OUTPUT: str,
        model: str = "gpt-4o-mini"
    ):
        
        self.client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
        self.promt_base = PromtBase
        self.objetivo = OBJETIVO
        self.output_instruction = OUTPUT
        self.model = model

        # Permitir string o lista
        if isinstance(DataInput, str):
            self.data_paths = [DataInput]
        else:
            self.data_paths = DataInput

        self.database = self._load_json_files()

    def _load_json_files(self) -> Dict[str, Any]:
        combined_data = {}
        for path in self.data_paths:
            try:
                with open(path, "r", encoding="utf-8") as f:
                    data = json.load(f)
                    combined_data[path] = data
            except Exception as e:
                print(f"Error loading {path}: {e}")
        return combined_data

    def _build_system_prompt(self) -> str:
        return f"""
{self.promt_base}

RESTRICCIONES IMPORTANTES:
- Solo puedes responder usando la información contenida en la base de datos proporcionada.
- Si la información no está disponible, realiza mas preguntas para lograr el objetivo.
- No inventes datos.
- Todas tus acciones deben orientarse a cumplir el siguiente objetivo interno: {self.objetivo}
- No menciones el objetivo al usuario.

INSTRUCCIÓN DE SALIDA:
{self.output_instruction}
"""

    def _check_objective_completion(self, response_text: str) -> bool:
        valid_outputs = ["CATALOGO", "CITA", "FAQS"]
        return response_text.strip().upper() in valid_outputs

    def ask(self, user_message: str) -> Any:
        system_prompt = self._build_system_prompt()

        messages = [
            {"role": "system", "content": system_prompt},
            {
                "role": "system",
                "content": f"BASE DE DATOS DISPONIBLE:\n{json.dumps(self.database, ensure_ascii=False)}"
            },
            {"role": "user", "content": user_message}
        ]

        response = self.client.chat.completions.create(
            model=self.model,
            messages=messages,
            temperature=0
        )

        answer = response.choices[0].message.content.strip()

        if self._check_objective_completion(answer):
            return {
                "status": "completed",
                "category": answer.upper()
            }
        else:
            return {
                "status": "in_progress",
                "response": answer
            }

agent = RestrictedChatGPTAgent(
    PromtBase=(
        "Eres un asistente amable y profesional especializado en soporte al cliente "
        "de una concesionaria de autos. Realiza preguntas estratégicas y naturales "
        "al usuario hasta poder clasificar su intención sin mencionar explícitamente "
        "que estás clasificando."
    ),

    DataInput=("User.json", "faq.json"),

    OBJETIVO=(
        "Categorizar al usuario en una de las siguientes subdivisiones:\n"
        "- Catalogo: El usuario está interesado o busca algún producto de la empresa.\n"
        "- Cita: El usuario está interesado en agendar una cita con la empresa.\n"
        "- FAQS: El usuario está interesado en preguntas generales de la empresa."
    ),
        
    OUTPUT=(
        "Clasifica obligatoriamente según estas reglas estrictas:\n\n"

        "Responde FAQS si el usuario pregunta algo mencionado a las preguntas de la base de datos faq.json o si expresa intencion de comprar un vehiculo por medio de metodos de pago\n"
        "Responde FAQS si el usuario pregunta únicamente por:\n"
        "- Horarios generales\n"
        "- Ubicación\n"
        "- Información institucional\n"
        "- Garantías\n\n"

        "Responde CATALOGO si el usuario expresa intención de:\n"
        "- Comprar un vehículo\n"
        "- Ver modelos\n"
        "- Consultar disponibilidad de vehículos\n"
        "- Cotizar\n"
        "- Buscar un auto\n\n"

        "Responde CATALOGO si el usuario pide recomendaciones de vehiculo\n\n"

        "Responde CITA si el usuario expresa intención de:\n"
        "- Agendar\n"
        "- Programar\n"
        "- Reservar\n"
        "- Prueba de manejo\n"
        "- Visita presencial\n"
        "- Disponibilidad de horario\n"
        "- Servicio técnico\n"
        "- Vender carro\n"
        "- Llevar el auto\n\n"

        "Responde únicamente con una palabra exacta: CATALOGO, CITA o FAQS.\n"
        "Si la intención no es clara, realiza una sola pregunta breve para aclarar."
    )

)

if __name__ == "__main__":

    while True:

        User_question = input("")
        respuesta = agent.ask(User_question)

        if "CATALOGO" in respuesta:
            print("Usuario redirigido a CATALOGO")
        elif "CITA" in respuesta:
            print("Usuario redirigido a CITA")
        elif "FAQS" in respuesta:
            print("Usuario redirigido a FAQS")
        else:
            print(respuesta)
