import dash
from dash import dcc, html, Input, Output
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import numpy as np

app = dash.Dash(__name__)
server = app.server  # Requerido para Gunicorn en Render

def simular_pid(Kp, Ki, Kd, setpoint, perturbacion, max_u=20.0):
    dt = 0.01
    t_max = 10.0
    tiempos = np.arange(0, t_max, dt)
    
    # Parámetros físicos del sistema (Inercia y Fricción Viscosa)
    J = 0.5   
    b = 0.8   
    
    posicion = 0.0
    velocidad = 0.0
    integral = 0.0
    error_previo = 0.0
    
    historia_pos = []
    historia_u = []
    historia_setpoint = []
    
    for t in tiempos:
        # Se introduce la perturbación externa a los 5 segundos
        f_ext = perturbacion if t >= 5.0 else 0.0
        
        # Cálculo del error
        error = setpoint - posicion
        integral += error * dt
        derivada = (error - error_previo) / dt
        
        # Ley de control PID
        u = Kp * error + Ki * integral + Kd * derivada
        
        # Saturación del actuador (Límite físico de torque/voltaje)
        u_clamped = np.clip(u, -max_u, max_u)
        
        # Modelo dinámico del sistema: J*a + b*v = u + f_ext
        aceleracion = (u_clamped + f_ext - b * velocidad) / J
        
        # Integración por método de Euler
        velocidad += aceleracion * dt
        posicion += velocidad * dt
        
        error_previo = error
        
        historia_pos.append(posicion)
        historia_u.append(u_clamped)
        historia_setpoint.append(setpoint)
        
    return tiempos, historia_pos, historia_u, historia_setpoint

app.layout = html.Div([
    html.H2("Simulador Interactivo de Control PID", style={'textAlign': 'center'}),
    
    html.Div([
        # Gráficos
        html.Div([
            dcc.Graph(id='pid-graph', style={'height': '75vh'})
        ], style={'width': '65%', 'display': 'inline-block', 'verticalAlign': 'top'}),
        
        # Panel de Controles
        html.Div([
            html.H4("Parámetros del Controlador PID"),
            
            html.Label("Ganancia Proporcional (Kp):"),
            dcc.Slider(id='slider-kp', min=0, max=50, step=0.5, value=15.0, marks={i: str(i) for i in range(0, 51, 10)}, tooltip={"placement": "bottom"}),
            
            html.Label("Ganancia Integral (Ki):"),
            dcc.Slider(id='slider-ki', min=0, max=20, step=0.2, value=2.0, marks={i: str(i) for i in range(0, 21, 5)}, tooltip={"placement": "bottom"}),
            
            html.Label("Ganancia Derivativa (Kd):"),
            dcc.Slider(id='slider-kd', min=0, max=10, step=0.1, value=3.0, marks={i: str(i) for i in range(0, 11, 2)}, tooltip={"placement": "bottom"}),
            
            html.Hr(),
            html.H4("Consigna y Perturbación"),
            
            html.Label("Setpoint / Referencia:"),
            dcc.Slider(id='slider-sp', min=-10, max=10, step=0.5, value=5.0, marks={i: str(i) for i in range(-10, 11, 5)}, tooltip={"placement": "bottom"}),
            
            html.Label("Perturbación Externa (en t = 5s):"),
            dcc.Slider(id='slider-dist', min=-10, max=10, step=0.5, value=-4.0, marks={i: str(i) for i in range(-10, 11, 5)}, tooltip={"placement": "bottom"}),
            
        ], style={'width': '30%', 'display': 'inline-block', 'paddingLeft': '3%', 'verticalAlign': 'top'})
    ])
])

@app.callback(
    Output('pid-graph', 'figure'),
    [Input('slider-kp', 'value'),
     Input('slider-ki', 'value'),
     Input('slider-kd', 'value'),
     Input('slider-sp', 'value'),
     Input('slider-dist', 'value')]
)
def update_pid(kp, ki, kd, sp, dist):
    t, pos, u, setpoint = simular_pid(kp, ki, kd, sp, dist)
    
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.12,
                        subplot_titles=("Respuesta Temporal del Sistema", "Señal de Control u(t) - Esfuerzo del Actuador"))
    
    fig.add_trace(go.Scatter(x=t, y=setpoint, mode='lines', name='Setpoint', line=dict(color='red', dash='dash')), row=1, col=1)
    fig.add_trace(go.Scatter(x=t, y=pos, mode='lines', name='Salida Posición', line=dict(color='#1f77b4', width=2.5)), row=1, col=1)
    
    fig.add_trace(go.Scatter(x=t, y=u, mode='lines', name='Control u(t)', line=dict(color='#2ca02c')), row=2, col=1)
    
    fig.update_layout(
        margin=dict(l=20, r=20, t=40, b=20),
        showlegend=True,
        xaxis2=dict(title="Tiempo (segundos)"),
        yaxis1=dict(title="Posición"),
        yaxis2=dict(title="Torque / Voltaje")
    )
    return fig

if __name__ == '__main__':
    app.run(debug=False)