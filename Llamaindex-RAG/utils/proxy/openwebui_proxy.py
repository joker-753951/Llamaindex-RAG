import socket
import threading
import json
import time

LOCAL_PORT = 11435 # 假
REMOTE_HOST = 'localhost'
REMOTE_PORT = 11434  # 真

import socket

def send_message(message, host='127.0.0.1', port=12345):
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.connect((host, port))
        s.sendall(message.encode("utf-8"))
        response = b''
        while True:
            tmp=s.recv(1024)
            if not tmp:
                break
            response+=tmp
        print("Response from server:", response.decode("utf-8"))
        print(type(response))
        return response.decode("utf-8")
    
def handle_client(client_socket):
    # 连接到远程服务器
    remote_socket = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    remote_socket.connect((REMOTE_HOST, REMOTE_PORT))

    def forward(src, dst):
        while True:
            # data = b''
            # while True:
            #     tmp=src.recv(1024)
            #     if not tmp:
            #         break
            #     data+=tmp
            # if len(data) == 0:
            #     break
            # print(data,len(data))
            data = src.recv(1024)
            if not data:
                break
            print(data,len(data))
            if data.decode('utf-8', errors='ignore')[:4] == "POST":
                print("++++++++++++++++++++++++++++++++++++++++++++++++++++++++++")
                # print(src,data)
                print("__________________________________________________________")
                data_str = str(data, encoding = "utf-8")

                # header_end = data.find("\r\n\r\n")
                header_end = len(data_str.split("\r\n\r\n")[0])
                if header_end == -1:
                    raise ValueError("Header end not found")

                headers_part = data_str[:header_end]
                body_str = data_str[header_end + 4:]  

                try:
                    body_json = json.loads(body_str)
                except json.JSONDecodeError as e:
                    raise ValueError(f"Invalid JSON: {e}")

                print(body_json)
                if body_json.get("messages"):
                    for msg in body_json["messages"]:
                        if msg["role"] == "user":
                            # print(msg["content"])
                            # msg["content"] = "1+1等于几？"
                            msg["content"] = send_message(msg["content"])

                new_body_str = json.dumps(body_json, ensure_ascii=False)  
                new_body_bytes = new_body_str.encode('utf-8')  

                header_lines = headers_part.split('\r\n')
                new_headers = []
                for line in header_lines:
                    if line.lower().startswith("content-length:"):
                        new_headers.append(f"Content-Length: {len(new_body_bytes)}")
                    else:
                        new_headers.append(line)

                new_http_request = '\r\n'.join(new_headers) + '\r\n\r\n' + new_body_str
                new_http_bytes = new_http_request.encode('utf-8')  
                dst.sendall(new_http_bytes)
                continue
            dst.sendall(data)

    threading.Thread(target=forward, args=(client_socket, remote_socket)).start()
    threading.Thread(target=forward, args=(remote_socket, client_socket)).start()

def start_proxy():
    server = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    server.bind(('127.0.0.1', LOCAL_PORT))
    server.listen(5)
    print(f"Proxy listening on port {LOCAL_PORT}, forwarding to {REMOTE_HOST}:{REMOTE_PORT}")

    while True:
        client_sock, addr = server.accept()
        print(f"[+] Connection from {addr}")
        threading.Thread(target=handle_client, args=(client_sock,)).start()

if __name__ == '__main__':
    start_proxy()