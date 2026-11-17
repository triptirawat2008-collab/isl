// src/services/mlService.js

class MLService {
  constructor() {
    this.ws = null;

    this.status = 'disconnected';

    this.listeners = new Set();

    this.backendUrl = 'ws://127.0.0.1:8000/ws/isl-recognize';

    this.connectionGeneration = 0;

    this.connectPromise = null;
  }

  subscribe(callback) {
    if (typeof callback !== 'function') {
      return () => {};
    }

    this.listeners.add(callback);

    return () => {
      this.listeners.delete(callback);
    };
  }

  notify(event, data = null) {
    for (const listener of Array.from(this.listeners)) {
      try {
        listener(event, data);
      } catch (error) {
        console.error('MLService listener error:', error);
      }
    }
  }

  setStatus(status) {
    if (this.status === status) {
      return;
    }

    this.status = status;

    console.log(`MLService status: ${status}`);

    this.notify('statusChange', status);
  }

  isConnected() {
    return (
      this.ws &&
      this.ws.readyState === WebSocket.OPEN
    );
  }

  connect(url = this.backendUrl) {
    // Already connected.
    if (this.ws && this.ws.readyState === WebSocket.OPEN) {
      console.log('MLService: already connected');
      return Promise.resolve();
    }

    // Already connecting.
    if (
      this.ws &&
      this.ws.readyState === WebSocket.CONNECTING &&
      this.connectPromise
    ) {
      return this.connectPromise;
    }

    this.backendUrl = url;

    const generation = ++this.connectionGeneration;

    console.log('MLService: connecting to', this.backendUrl);

    this.setStatus('connecting');

    this.connectPromise = new Promise((resolve, reject) => {
      let settled = false;

      const socket = new WebSocket(this.backendUrl);

      this.ws = socket;

      const resolveOnce = () => {
        if (!settled) {
          settled = true;
          resolve();
        }
      };

      const rejectOnce = (error) => {
        if (!settled) {
          settled = true;
          reject(error);
        }
      };

      socket.onopen = () => {
        // This socket is no longer the active socket.
        if (
          generation !== this.connectionGeneration ||
          this.ws !== socket
        ) {
          console.warn('MLService: ignoring stale socket open');
          try {
            socket.close();
          } catch (_) {}
          return;
        }

        console.log('MLService: WebSocket connected');

        this.setStatus('connected');

        this.notify('connected');

        resolveOnce();
      };

      socket.onmessage = (event) => {
        // Ignore messages from an old socket.
        if (
          generation !== this.connectionGeneration ||
          this.ws !== socket
        ) {
          console.warn('MLService: ignoring stale message');
          return;
        }

        try {
          const message = JSON.parse(event.data);

          console.log(
            'MLService message:',
            message.type || 'unknown'
          );

          if (message.type === 'connection') {
            this.notify('connection', message);

            return;
          }

          if (message.type === 'prediction') {
            /*
             * IMPORTANT:
             * A prediction must NEVER change the WebSocket
             * connection state.
             */
            this.notify('prediction', message);

            return;
          }

          if (message.type === 'error') {
            console.error(
              'Backend error:',
              message.message || message.error || message
            );

            this.notify('backendError', message);

            return;
          }

          this.notify('message', message);
        } catch (error) {
          console.error(
            'MLService: invalid JSON from backend:',
            error,
            event.data
          );

          this.notify('backendError', {
            message: 'Invalid response received from backend.',
          });
        }
      };

      socket.onerror = (event) => {
        if (
          generation !== this.connectionGeneration ||
          this.ws !== socket
        ) {
          return;
        }

        console.error('MLService WebSocket error:', event);

        this.notify('backendError', {
          message: 'WebSocket connection error.',
        });

        this.setStatus('error');

        rejectOnce(
          new Error('WebSocket connection error')
        );
      };

      socket.onclose = (event) => {
        if (
          generation !== this.connectionGeneration ||
          this.ws !== socket
        ) {
          console.log(
            'MLService: stale socket closed:',
            event.code,
            event.reason
          );

          return;
        }

        console.warn(
          `MLService: WebSocket closed. code=${event.code}, reason=${event.reason || 'none'}`
        );

        this.ws = null;

        this.connectPromise = null;

        this.setStatus('disconnected');

        this.notify('disconnected', {
          code: event.code,
          reason: event.reason,
          wasClean: event.wasClean,
        });

        rejectOnce(
          new Error(
            `WebSocket closed (${event.code})`
          )
        );
      };
    });

    return this.connectPromise;
  }

  sendFrame(base64Frame) {
    if (!base64Frame) {
      return false;
    }

    if (!this.ws) {
      console.warn('MLService: no WebSocket');
      return false;
    }

    if (this.ws.readyState !== WebSocket.OPEN) {
      console.warn(
        'MLService: WebSocket is not open. readyState =',
        this.ws.readyState
      );

      return false;
    }

    try {
      this.ws.send(
        JSON.stringify({
          type: 'frame',
          data: base64Frame,
        })
      );

      return true;
    } catch (error) {
      console.error(
        'MLService: failed to send frame:',
        error
      );

      return false;
    }
  }

  disconnect() {
    console.log('MLService: disconnect requested');

    /*
     * Invalidate all old socket callbacks BEFORE closing.
     * This prevents an old onclose/onmessage from changing
     * the state of a newly-created connection.
     */
    this.connectionGeneration += 1;

    const socket = this.ws;

    this.ws = null;

    this.connectPromise = null;

    this.setStatus('disconnected');

    if (socket) {
      try {
        socket.onopen = null;
        socket.onmessage = null;
        socket.onerror = null;
        socket.onclose = null;
      } catch (_) {}

      try {
        if (
          socket.readyState === WebSocket.OPEN ||
          socket.readyState === WebSocket.CONNECTING
        ) {
          socket.close(1000, 'Client disconnected');
        }
      } catch (error) {
        console.warn(
          'MLService: socket close failed:',
          error
        );
      }
    }
  }
}

const mlServiceInstance = new MLService();

export default mlServiceInstance;
export { MLService };