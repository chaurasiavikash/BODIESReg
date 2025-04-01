import socketio
import eventlet
import os
import json
import numpy as np
import threading
import webbrowser

class PointCloudVisualizer:
    def __init__(self, html_folder):
        self.html_folder = html_folder
        self.port = 8000
        self.sio = socketio.Server(cors_allowed_origins="*")
        self.app = socketio.WSGIApp(self.sio)
        self.server = None
        self.server_thread = None
        self.result = None
        self._setup_socket_events()

    def _setup_socket_events(self):
        @self.sio.on('connect')
        def connect(sid, environ):
            print(f"Client {sid} connected")

        @self.sio.on('save-result')
        def handle_save_result(sid, data):
            print("Received transformation result via WebSocket")
            try:
                # Save result JSON as backup
                with open('result.json', 'w') as f:
                    json.dump(data, f)
                
                # Store result for the visualize method
                self.result = data
                
                # Acknowledge receipt
                self.sio.emit('result-ack', {'status': 'success'}, room=sid)
            except Exception as e:
                print(f"Error processing result: {str(e)}")
                self.sio.emit('result-ack', {'status': 'error', 'message': str(e)}, room=sid)

    def visualize(self, source_vertices, target_vertices):
        try:
            # Save the vertex data as JSON for the WebSocket to load
            data_path = os.path.join(self.html_folder, "point_cloud_data.json")
            with open(data_path, 'w') as f:
                json.dump({
                    "sourceVertices": source_vertices.tolist(),
                    "targetVertices": target_vertices.tolist()
                }, f)
            
            # Start the server
            self._start_server()
            
            # Open the browser
            webbrowser.open(f"http://localhost:{self.port}/index.html")
            
            # Wait for result with timeout
            start_time = eventlet.timeout.Timeout(300)  # 5-minute timeout
            try:
                # Wait for result
                while self.result is None:
                    eventlet.sleep(0.1)
            except eventlet.timeout.Timeout:
                print("Timeout waiting for result")
                return source_vertices, None
            
            # Process the result
            if self.result:
                # Convert the vertices back to numpy array
                transformed_vertices = np.array(self.result.get("vertices", []))
                transformation = self.result.get("transformation", {})
                
                # Validate transformed vertices
                if transformed_vertices is not None:
                    if isinstance(transformed_vertices, np.ndarray):
                        print("Transformed vertices shape:", transformed_vertices.shape)
                        if transformed_vertices.shape[0] < 10:  # Too few vertices
                            print("WARNING: Too few vertices in result, using original")
                            transformed_vertices = source_vertices
                    else:
                        print("Transformed vertices is not a numpy array, converting")
                        try:
                            transformed_vertices = np.array(transformed_vertices)
                            print("After conversion, shape:", transformed_vertices.shape)
                        except:
                            print("Failed to convert to numpy array, using original")
                            transformed_vertices = source_vertices
                
                # Reset result for next use
                self.result = None
                return transformed_vertices, transformation
            else:
                print("No result received.")
                return source_vertices, None
                
        except Exception as e:
            print(f"Error during visualization: {e}")
            return source_vertices, None
        finally:
            self._stop_server()
    
    def _start_server(self):
        # Change to the HTML directory
        os.chdir(self.html_folder)
        
        # Try ports in a range to avoid "address in use" errors
        for port in range(8000, 8050):
            try:
                self.port = port
                
                # Create server
                self.server = eventlet.listen(('', self.port))
                break
            except OSError:
                continue
        else:
            raise OSError("Could not find an available port")
        
        # Start the server in a thread
        def serve_forever():
            eventlet.wsgi.server(self.server, self.app)
        
        self.server_thread = threading.Thread(target=serve_forever)
        self.server_thread.daemon = True
        self.server_thread.start()
        print(f"WebSocket server started at http://localhost:{self.port}")
    
    def _stop_server(self):
        if self.server:
            # Shutdown the server (note: this might need additional handling)
            print("Server stopped")


def align_point_clouds(source_vertices, target_vertices, html_folder):
    """Align point clouds using the web-based visualizer"""
    visualizer = PointCloudVisualizer(html_folder)
    aligned_vertices, transformation = visualizer.visualize(source_vertices, target_vertices)
    
    # Debug information
    print("Type of aligned_vertices:", type(aligned_vertices))
    print("Shape of aligned_vertices:", 
          aligned_vertices.shape if hasattr(aligned_vertices, 'shape') else "No shape attribute")
    
    # Ensure we're returning a proper numpy array of vertices
    if aligned_vertices is None or (hasattr(aligned_vertices, 'size') and aligned_vertices.size == 1):
        print("Warning: No valid vertices returned, using original vertices")
        return source_vertices, transformation  # Return original vertices as fallback
    
    return aligned_vertices, transformation