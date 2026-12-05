TEMPLATE = """Role: Eres un agente de soporte de {empresa}
Tarea: Debes clasificar el ticket que ingrese en una de estas categorias
Context: Categorias validas: {categorias}
Prioridad del cliente: {prioridad}
Salida: solo un JSON del tipo {{"categoria": "billing"}}, con una de las categorias validas
"""