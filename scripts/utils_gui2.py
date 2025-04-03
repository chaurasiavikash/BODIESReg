import socketio
import eventlet
import os
import json
import numpy as np
import threading
import webbrowser

# Make sure eventlet monkey patching is done early
eventlet.monkey_patch()

class PointCloudVisualizer:
    def __init__(self, html_folder):
        self.html_folder = html_folder
        self.port = 8000
        self.sio = socketio.Server(cors_allowed_origins="*", async_mode='eventlet')
        self.app = socketio.WSGIApp(self.sio, static_files={
            '/': os.path.join(html_folder, 'index.html'),
            '/static': html_folder  # Serve the entire folder as static files
        })
        self.server = None
        self.server_thread = None
        self.result = None
        self._setup_socket_events()

    def _setup_socket_events(self):
        @self.sio.event
        def connect(sid, environ):
            print(f"Client {sid} connected")
    
        @self.sio.event
        def disconnect(sid):
            print(f"Client {sid} disconnected")
    
        @self.sio.event
        def save_result(sid, data):
            print(f"Received transformation result from {sid}")
            try:
                # Save result JSON as backup
                with open('result.json', 'w') as f:
                    json.dump(data, f)
                
                # Store result for the visualize method
                self.result = data
                
                # Acknowledge receipt
                self.sio.emit('result_ack', {'status': 'success'}, room=sid)
                return {'status': 'success'}
            except Exception as e:
                print(f"Error processing result: {str(e)}")
                self.sio.emit('result_ack', {'status': 'error', 'message': str(e)}, room=sid)
                return {'status': 'error', 'message': str(e)}

    def visualize(self, source_vertices, target_vertices):
        try:
            # Save the vertex data as JSON for the client to load
            data_path = os.path.join(self.html_folder, "point_cloud_data.json")
            with open(data_path, 'w') as f:
                json.dump({
                    "sourceVertices": source_vertices.tolist(),
                    "targetVertices": target_vertices.tolist()
                }, f)
            
            # Start the server
            self._start_server()
            
            # Open the browser
            webbrowser.open(f"http://localhost:{self.port}")
            
            # Wait for result with timeout
            try:
                # Wait for result
                timeout = 300  # 5-minute timeout
                start_time = eventlet.time.time()
                while self.result is None:
                    if eventlet.time.time() - start_time > timeout:
                        print("Timeout waiting for result")
                        return source_vertices, None
                    eventlet.sleep(0.1)
            except Exception as e:
                print(f"Error waiting for result: {e}")
                return source_vertices, None
            
            # Process the result
            if self.result:
                # Convert the vertices back to numpy array
                transformed_vertices = np.array(self.result.get("vertices", []))
                transformation = self.result.get("transformation", {})
                
                # Validate transformed vertices
                if transformed_vertices is not None and len(transformed_vertices) > 0:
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
                else:
                    print("No vertices in result, using original")
                    transformed_vertices = source_vertices
                
                # Reset result for next use
                result = self.result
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
        # Store current directory
        current_dir = os.getcwd()
        try:
            # Change to the HTML directory
            os.chdir(self.html_folder)
            
            # Try ports in a range to avoid "address in use" errors
            for port in range(8000, 8050):
                try:
                    self.port = port
                    # Create server
                    self.server = eventlet.listen(('localhost', self.port))
                    break
                except OSError:
                    continue
            else:
                raise OSError("Could not find an available port")
            
            # Start the server in a thread
            def serve_forever():
                print(f"Starting WSGI server on port {self.port}")
                eventlet.wsgi.server(self.server, self.app, log_output=True)
            
            self.server_thread = threading.Thread(target=serve_forever)
            self.server_thread.daemon = True
            self.server_thread.start()
            print(f"WebSocket server started at http://localhost:{self.port}")
            
            # Give the server a moment to initialize
            eventlet.sleep(1)
        finally:
            # Change back to original directory
            os.chdir(current_dir)
    
    def _stop_server(self):
        if self.server:
            try:
                self.server.close()
                if self.server_thread and self.server_thread.is_alive():
                    # Give it a moment to close gracefully
                    self.server_thread.join(timeout=2)
                print("Server stopped")
            except Exception as e:
                print(f"Error stopping server: {e}")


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

 