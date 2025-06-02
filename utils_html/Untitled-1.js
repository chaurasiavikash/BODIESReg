
  console.log("Sending result to server...");
  
  // First attempt - try to use fetch API to send data to the server
  fetch('/save-result', {
    method: 'POST',
    headers: {
      'Content-Type': 'application/json'
    },
    body: JSON.stringify(result)
  })
  .then(response => {
    if (response.ok) {
      console.log("Data sent successfully via HTTP");
      showStatusMessage("Transformation applied successfully!");
    } else {
      console.error("HTTP request failed, falling back to file download method");
      // Fall back to file download method
      saveTransformationToFiles(result);
    }
  })
  .catch(error => {
    console.error("Error sending data:", error);
    // Fall back to file download method
    saveTransformationToFiles(result);
  });