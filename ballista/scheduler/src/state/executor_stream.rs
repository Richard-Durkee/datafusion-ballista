// Licensed to the Apache Software Foundation (ASF) under one
// or more contributor license agreements.  See the NOTICE file
// distributed with this work for additional information
// regarding copyright ownership.  The ASF licenses this file
// to you under the Apache License, Version 2.0 (the
// "License"); you may not use this file except in compliance
// with the License.  You may obtain a copy of the License at
//
//   http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing,
// software distributed under the License is distributed on an
// "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY
// KIND, either express or implied.  See the License for the
// specific language governing permissions and limitations
// under the License.

//! The scheduler's end of an executor-opened stream.
//!
//! An executor that uses stream delivery calls `OpenExecutorStream` and keeps
//! the call open. The scheduler sends each request it would otherwise make as
//! an `ExecutorGrpc` call down the response stream as an [`ExecutorCommand`],
//! numbered, and the executor answers each one with an
//! [`ExecutorCommandReply`] carrying the same number on the request stream.

use ballista_core::error::{BallistaError, Result};
use ballista_core::serde::protobuf::{
    ExecutorCommand, ExecutorCommandReply, executor_command, executor_command_reply,
};
use parking_lot::Mutex;
use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Duration;
use tokio::sync::{mpsc, oneshot};
use tonic::Status;

/// What the scheduler's side of the stream yields to the executor.
pub(crate) type CommandItem = std::result::Result<ExecutorCommand, Status>;

/// Commands buffered for an executor before `call` waits for room.
const COMMAND_BUFFER: usize = 64;

/// One executor's open stream: sends commands down it and matches the
/// executor's replies to the calls waiting for them.
pub(crate) struct ExecutorStream {
    /// `None` once the stream is closed. Dropping the last sender ends the
    /// response stream, which ends the executor's call.
    commands: Mutex<Option<mpsc::Sender<CommandItem>>>,
    /// Calls waiting for a reply, by command id.
    pending: Mutex<HashMap<u64, oneshot::Sender<executor_command_reply::Result>>>,
    next_id: AtomicU64,
    /// How long a call waits for room in the stream and then for its reply.
    timeout: Duration,
}

impl ExecutorStream {
    /// A new stream, and the receiver the response stream is built from.
    pub(crate) fn new(timeout: Duration) -> (Self, mpsc::Receiver<CommandItem>) {
        let (sender, receiver) = mpsc::channel(COMMAND_BUFFER);
        let stream = Self {
            commands: Mutex::new(Some(sender)),
            pending: Mutex::new(HashMap::new()),
            next_id: AtomicU64::new(1),
            timeout,
        };
        (stream, receiver)
    }

    /// Sends `command` to the executor and waits for its reply.
    pub(crate) async fn call(
        &self,
        command: executor_command::Command,
    ) -> Result<executor_command_reply::Result> {
        let sender = self
            .commands
            .lock()
            .clone()
            .ok_or_else(|| stream_error("the executor's stream is closed"))?;
        let command_id = self.next_id.fetch_add(1, Ordering::Relaxed);
        let (reply_sender, reply) = oneshot::channel();
        self.pending.lock().insert(command_id, reply_sender);

        let result = tokio::time::timeout(self.timeout, async {
            sender
                .send(Ok(ExecutorCommand {
                    command_id,
                    command: Some(command),
                }))
                .await
                .map_err(|_| stream_error("the executor's stream is closed"))?;
            // Dropping the sender here, not at the end of the call, lets a
            // stream closed while this call waits for its reply end.
            drop(sender);
            reply.await.map_err(|_| {
                stream_error("the executor's stream closed before it replied")
            })
        })
        .await;

        match result {
            Ok(Ok(executor_command_reply::Result::Error(message))) => {
                Err(BallistaError::GrpcActionError(message))
            }
            Ok(Ok(reply)) => Ok(reply),
            Ok(Err(e)) => {
                self.pending.lock().remove(&command_id);
                Err(e)
            }
            Err(_) => {
                self.pending.lock().remove(&command_id);
                Err(stream_error(&format!(
                    "the executor did not reply within {:?}",
                    self.timeout
                )))
            }
        }
    }

    /// Queues `command` without waiting for its reply. The command is
    /// queued before this returns, so the executor still receives it if the
    /// stream is closed right after.
    pub(crate) fn notify(&self, command: executor_command::Command) -> Result<()> {
        let sender = self
            .commands
            .lock()
            .clone()
            .ok_or_else(|| stream_error("the executor's stream is closed"))?;
        let command_id = self.next_id.fetch_add(1, Ordering::Relaxed);
        sender
            .try_send(Ok(ExecutorCommand {
                command_id,
                command: Some(command),
            }))
            .map_err(|_| stream_error("the executor's stream is full or closed"))
    }

    /// Hands the executor's `reply` to the call waiting for it. A reply that
    /// nothing waits for, because its call timed out, is dropped.
    pub(crate) fn complete(&self, reply: ExecutorCommandReply) {
        let waiting = self.pending.lock().remove(&reply.command_id);
        match (waiting, reply.result) {
            (Some(waiting), Some(result)) => {
                let _ = waiting.send(result);
            }
            (Some(_), None) => {
                log::warn!(
                    "Executor replied to command {} without a result",
                    reply.command_id
                );
            }
            (None, _) => {
                log::debug!(
                    "Dropping a reply to command {} that nothing waits for",
                    reply.command_id
                );
            }
        }
    }

    /// Closes the stream. The executor's call ends once calls in flight have
    /// sent their commands, and every call still waiting for a reply fails.
    pub(crate) fn close(&self) {
        self.commands.lock().take();
        self.pending.lock().clear();
    }
}

fn stream_error(message: &str) -> BallistaError {
    BallistaError::GrpcConnectionError(message.to_string())
}

#[cfg(test)]
mod tests {
    use super::*;
    use ballista_core::serde::protobuf::{CancelTasksParams, CancelTasksResult};

    fn cancel() -> executor_command::Command {
        executor_command::Command::CancelTasks(CancelTasksParams { task_infos: vec![] })
    }

    #[tokio::test]
    async fn a_call_gets_the_reply_with_its_command_id() {
        let (stream, mut commands) = ExecutorStream::new(Duration::from_secs(10));
        let stream = std::sync::Arc::new(stream);
        let caller = tokio::spawn({
            let stream = stream.clone();
            async move { stream.call(cancel()).await }
        });

        let command = commands.recv().await.unwrap().unwrap();
        stream.complete(ExecutorCommandReply {
            command_id: command.command_id,
            result: Some(executor_command_reply::Result::CancelTasks(
                CancelTasksResult { cancelled: true },
            )),
        });

        match caller.await.unwrap().unwrap() {
            executor_command_reply::Result::CancelTasks(result) => {
                assert!(result.cancelled)
            }
            other => panic!("unexpected reply {other:?}"),
        }
    }

    #[tokio::test]
    async fn an_error_reply_fails_the_call() {
        let (stream, mut commands) = ExecutorStream::new(Duration::from_secs(10));
        let stream = std::sync::Arc::new(stream);
        let caller = tokio::spawn({
            let stream = stream.clone();
            async move { stream.call(cancel()).await }
        });
        let command = commands.recv().await.unwrap().unwrap();
        stream.complete(ExecutorCommandReply {
            command_id: command.command_id,
            result: Some(executor_command_reply::Result::Error("no".to_string())),
        });
        assert!(caller.await.unwrap().is_err());
    }

    #[tokio::test]
    async fn closing_fails_waiting_calls_and_ends_the_stream() {
        let (stream, mut commands) = ExecutorStream::new(Duration::from_secs(10));
        let stream = std::sync::Arc::new(stream);
        let caller = tokio::spawn({
            let stream = stream.clone();
            async move { stream.call(cancel()).await }
        });
        assert!(commands.recv().await.is_some());
        stream.close();

        assert!(caller.await.unwrap().is_err());
        assert!(commands.recv().await.is_none(), "the stream should end");
        assert!(stream.call(cancel()).await.is_err());
    }

    #[tokio::test]
    async fn a_notified_command_survives_closing() {
        let (stream, mut commands) = ExecutorStream::new(Duration::from_secs(10));
        stream.notify(cancel()).expect("queued");
        stream.close();
        assert!(
            commands.recv().await.is_some(),
            "the queued command is delivered"
        );
        assert!(commands.recv().await.is_none());
    }

    #[tokio::test(start_paused = true)]
    async fn a_call_times_out_without_a_reply() {
        let (stream, _commands) = ExecutorStream::new(Duration::from_secs(1));
        assert!(stream.call(cancel()).await.is_err());
        assert!(stream.pending.lock().is_empty());
    }
}
