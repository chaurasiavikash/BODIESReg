

import http.server
import socketserver
import webbrowser
import os
import json
import numpy as np
import threading
import time
class CustomHTTPRequestHandler(http.server.SimpleHTTPRequestHandler):
    def __init__(self, *args, result_queue=None, **kwargs):
        self.result_queue = result_queue
        super().__init__(*args, **kwargs)
    
    def do_POST(self):
        """Handle POST requests to save transformation results"""
        if self.path == '/save-result':
            content_length = int(self.headers['Content-Length'])
            post_data = self.rfile.read(content_length)
            
            try:
                result = json.loads(post_data.decode('utf-8'))
                print("Received transformation result via HTTP POST")
                
                # Signal that we have a result through the queue
                if self.result_queue is not None:
                    self.result_queue.put(result)
                    print("Result added to queue")
                
                # Also save to files as backup
                with open('result.json', 'w') as f:
                    json.dump(result, f)
                
                with open('alignment_completed.signal', 'w') as f:
                    f.write('done')
                
                # Send success response
                self.send_response(200)
                self.send_header('Content-type', 'text/plain')
                self.send_header('Access-Control-Allow-Origin', '*')
                self.end_headers()
                self.wfile.write(b'Result saved successfully')
            except Exception as e:
                print(f"Error processing POST data: {str(e)}")
                # Handle errors
                self.send_response(400)
                self.send_header('Content-type', 'text/plain')
                self.send_header('Access-Control-Allow-Origin', '*')
                self.end_headers()
                self.wfile.write(f'Error: {str(e)}'.encode('utf-8'))
        else:
            # Handle unknown endpoints
            self.send_response(404)
            self.send_header('Content-type', 'text/plain')
            self.send_header('Access-Control-Allow-Origin', '*')
            self.end_headers()
            self.wfile.write(b'Not found')
    
    def do_OPTIONS(self):
        """Handle preflight OPTIONS requests for CORS"""
        self.send_response(200)
        self.send_header('Access-Control-Allow-Origin', '*')
        self.send_header('Access-Control-Allow-Methods', 'GET, POST, OPTIONS')
        self.send_header('Access-Control-Allow-Headers', 'Content-Type')
        self.end_headers()

class PointCloudVisualizer:
    def __init__(self, html_folder):
        self.html_folder = html_folder
        self.port = 8000
        self.server = None
        self.server_thread = None
        self.result_queue = None
    
    def visualize(self, source_vertices, target_vertices):
        try:
            import queue
            self.result_queue = queue.Queue()
            
            # Save the vertex data as JSON for the HTML/JavaScript to load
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
            
            # Wait for the result either through queue or signal file
            result_path = os.path.join(self.html_folder, "result.json")
            signal_path = os.path.join(self.html_folder, "alignment_completed.signal")
            
            if os.path.exists(result_path):
                os.remove(result_path)  # Remove any old result file
            
            if os.path.exists(signal_path):
                os.remove(signal_path)  # Remove any old signal file
            
            print("Waiting for alignment to be completed... (Click 'Apply' in the UI when done)")
            
            # Wait for result either through queue or signal file
            result = None
            try:
                # Wait for result from queue with timeout
                while True:
                    try:
                        result = self.result_queue.get(timeout=0.5)
                        print("Result received from HTTP request")
                        break
                    except queue.Empty:
                        # Check if signal file exists as fallback
                        if os.path.exists(signal_path) and os.path.exists(result_path):
                            with open(result_path, 'r') as f:
                                result = json.load(f)
                            print("Result received from files")
                            break
            except KeyboardInterrupt:
                print("Visualization interrupted.")
                return source_vertices, None
            
            if result:
                # Convert the vertices back to numpy array
                transformed_vertices = np.array(result.get("vertices", []))
                transformation = result.get("transformation", {})
                
                # Clean up
                if os.path.exists(result_path):
                    os.remove(result_path)
                
                if os.path.exists(signal_path):
                    os.remove(signal_path)
                
                print("Alignment completed successfully.")

                # In the visualize method, just before returning the result:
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
                
                # Create custom handler that can access our result queue
                handler = lambda *args, **kwargs: CustomHTTPRequestHandler(
                    *args, result_queue=self.result_queue, **kwargs
                )
                
                self.server = socketserver.TCPServer(("", self.port), handler)
                break
            except OSError:
                continue
        else:
            raise OSError("Could not find an available port")
        
        # Start the server in a thread
        def serve_forever(server):
            with server:
                server.serve_forever()
        
        self.server_thread = threading.Thread(target=serve_forever, args=(self.server,))
        self.server_thread.daemon = True
        self.server_thread.start()
        print(f"Server started at http://localhost:{self.port}")
    
    def _stop_server(self):
        if self.server:
            self.server.shutdown()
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


